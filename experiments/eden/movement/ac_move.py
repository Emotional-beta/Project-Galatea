"""Eden 001-B. Train with python ac_move.py from this directory."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parent))
from ac import AC, CHUNK, GAMMA, HIDDEN, Policy, optimize

ACTIONS = 9


class MovePolicy(Policy):
    def __init__(self):
        nn.Module.__init__(self)
        self.gru = nn.GRU(18 + 1, HIDDEN)  # observation and previous reward
        self.actor = nn.Linear(HIDDEN, ACTIONS)
        self.critic = nn.Linear(HIDDEN, 1)


class MoveAC(AC):
    """Identical recurrent policy at birth, with optional per-life readout updates."""

    def __init__(self, n: int, plastic: bool, checkpoint=HERE / "move.pt"):
        self.net = MovePolicy()
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.net.eval().requires_grad_(False)
        self.h = torch.zeros(n, HIDDEN)
        self.last_reward = torch.zeros(n)
        self.alive = torch.ones(n, dtype=torch.bool)
        self.plastic = plastic
        if plastic:
            # Nine logit rows and one value row, each including a bias.
            self.residual = torch.zeros(n, ACTIONS + 1, HIDDEN + 1)
            self.trace = torch.zeros_like(self.residual)

    def _predict(self, obs):
        _, h = self.net.step(obs, self.last_reward, self.h)
        logits = self.net.actor(h)
        if self.plastic:
            logits += torch.bmm(self.residual[:, :ACTIONS], self._features(h)[:, :, None]).squeeze(2)
        return h, logits.softmax(1)

    def _value(self, h):
        return self.net.critic(h).squeeze(1) + (self.residual[:, ACTIONS] * self._features(h)).sum(1)

    def update(self, actions, rewards, next_obs, alive):
        live_next = torch.from_numpy(alive).clone()
        self.last_reward = torch.where(self.alive, torch.from_numpy(rewards), self.last_reward)
        if self.plastic:
            # Bootstrap with pre-update weights, without advancing recurrent memory.
            _, h_next = self.net.step(next_obs, self.last_reward, self.h)
            delta = self.last_reward + GAMMA * live_next * self._value(h_next) - self._value(self.h)
            score = F.one_hot(torch.as_tensor(actions, dtype=torch.long), num_classes=ACTIONS) - self.p
            gradients = F.pad(score, (0, 1), value=1.0)[:, :, None] * self._features(self.h)[:, None]
            trace = GAMMA * 0.9 * self.trace + gradients
            self.trace = torch.where(self.alive[:, None, None], trace, self.trace)
            change = (self.alive * delta)[:, None, None] * self.trace
            self.residual[:, :ACTIONS].add_(change[:, :ACTIONS], alpha=0.035)
            self.residual[:, ACTIONS].add_(change[:, ACTIONS], alpha=0.08)
        self.alive = live_next


@torch.no_grad()
def rollout(net, rng, n, horizon, mode):
    from world import World

    env = World(rng.integers(2, size=n), int(rng.integers(2**32)), mode=mode)
    h = torch.zeros(n, HIDDEN)
    reward = torch.zeros(n)
    steps = []
    for _ in range(horizon):
        x, next_h = net.step(env.obs(), reward, h)
        logp = net.actor(next_h).log_softmax(1)
        action = torch.multinomial(logp.exp(), 1)
        mask = torch.from_numpy(env.alive.copy())
        reward = torch.from_numpy(env.step(action[:, 0].numpy()).copy())
        steps.append((x, h, action, logp.gather(1, action), net.critic(next_h)[:, 0], mask, reward))
        h = next_h

    x, state, actions, old_logp, v, valid, rewards = map(torch.stack, zip(*steps))
    _, last_h = net.step(env.obs(), reward, h)
    bootstrap = net.critic(last_h)[:, 0] * torch.from_numpy(env.alive)
    next_v = torch.cat((v[1:] * valid[1:], bootstrap[None]))
    td = rewards + GAMMA * next_v - v
    adv = torch.zeros_like(v)
    gae = 0
    for t in reversed(range(horizon)):
        gae = adv[t] = valid[t] * (td[t] + GAMMA * 0.95 * gae)
    target = v + adv
    std, mean = torch.std_mean(adv[valid], correction=0)
    adv = (adv - mean) / (std + 1e-8)
    batch = x, state, actions, old_logp, valid, adv, target
    metrics = (valid.sum().item(), rewards.sum(0).mean().item(), env.alive.mean())
    return batch, metrics


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--home", type=int, default=0)
    parser.add_argument("--suffix", default="", help="Output suffix for move*.pt and train*.csv")
    args = parser.parse_args()
    if args.horizon < CHUNK or args.horizon % CHUNK:
        parser.error(f"horizon must be a positive multiple of {CHUNK}")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = MovePolicy()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
    with (HERE / f"train{args.suffix}.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "mode", "live_steps", "mean_return", "survival", "entropy"])
        for iteration in range(1, args.iterations + 1):
            mode = "home" if iteration <= args.home else "moving"
            batch, metrics = rollout(net, rng, args.worlds, args.horizon, mode)
            entropy = optimize(net, optimizer, batch)
            writer.writerow([iteration, mode, *metrics, entropy])
            if iteration % 25 == 0 or iteration == args.iterations:
                f.flush()
                print(iteration, mode, *metrics, entropy, flush=True)
                torch.save(net.state_dict(), HERE / f"move{args.suffix}.pt")


if __name__ == "__main__":
    train()
