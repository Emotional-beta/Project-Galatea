"""A/C common policy. Reproduce from this directory with python ac.py."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


HIDDEN = 32
GAMMA = 0.97
CHUNK = 32


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(10, HIDDEN)
        self.actor = nn.Linear(HIDDEN, 5)
        self.critic = nn.Linear(HIDDEN, 1)

    def step(self, obs, last_reward, h):
        x = torch.cat((torch.from_numpy(obs), last_reward[:, None]), dim=1)
        _, hidden = self.gru(x[None], h[None])
        return x, hidden[0]


class AC:
    """One independent row per life. Call probs then update once per step."""

    def __init__(self, n: int, plastic: bool, checkpoint: str):
        self.net = Policy()
        self.net.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        self.net.eval().requires_grad_(False)
        self.h = torch.zeros(n, HIDDEN)
        self.last_reward = torch.zeros(n)
        self.alive = torch.ones(n, dtype=torch.bool)
        self.plastic = plastic
        if plastic:
            # Five logit rows and one value row, each including a bias.
            self.residual = torch.zeros(n, 6, HIDDEN + 1)
            self.trace = torch.zeros_like(self.residual)

    @staticmethod
    def _features(h):
        return F.pad(h, (0, 1), value=1.0) / (HIDDEN + 1) ** 0.5

    def _predict(self, obs):
        _, h = self.net.step(obs, self.last_reward, self.h)
        logits = self.net.actor(h)
        if self.plastic:
            logits += torch.bmm(self.residual[:, :5], self._features(h)[:, :, None]).squeeze(2)
        return h, logits.softmax(1)

    def probe(self, obs):
        return self._predict(obs)[1].numpy()

    def probs(self, obs):
        h, self.p = self._predict(obs)
        self.h = torch.where(self.alive[:, None], h, self.h)
        return self.p.numpy().copy()

    def _value(self, h):
        return self.net.critic(h).squeeze(1) + (self.residual[:, 5] * self._features(h)).sum(1)

    def update(self, actions, rewards, next_obs, alive):
        live_next = torch.from_numpy(alive).clone()
        self.last_reward = torch.where(self.alive, torch.from_numpy(rewards), self.last_reward)
        if self.plastic:
            # Bootstrap with pre-update weights, without advancing recurrent memory.
            _, h_next = self.net.step(next_obs, self.last_reward, self.h)
            delta = self.last_reward + GAMMA * live_next * self._value(h_next) - self._value(self.h)
            score = F.one_hot(torch.from_numpy(actions), num_classes=5) - self.p
            gradients = F.pad(score, (0, 1), value=1.0)[:, :, None] * self._features(self.h)[:, None]
            trace = GAMMA * 0.9 * self.trace + gradients
            self.trace = torch.where(self.alive[:, None, None], trace, self.trace)
            change = (self.alive * delta)[:, None, None] * self.trace
            self.residual[:, :5].add_(change[:, :5], alpha=0.035)
            self.residual[:, 5].add_(change[:, 5], alpha=0.08)
        self.alive = live_next


@torch.no_grad()
def rollout(net, rng, n, horizon):
    from env import Config, Eden

    env = Eden(Config(delay=3, grace=0), rng.integers(2, size=n))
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


def optimize(net, optimizer, batch):
    # Recurrent PPO. Truncate gradients at 32 steps, retaining rollout states.
    entropies = []
    for _ in range(3):
        for i in torch.randperm(len(batch[0]) // CHUNK).tolist():
            span = slice(i * CHUNK, (i + 1) * CHUNK)
            x, state, actions, old_logp, valid, adv, target = (b[span] for b in batch)
            if not valid.any():
                continue
            h, _ = net.gru(x, state[:1].contiguous())
            logp = net.actor(h).log_softmax(2)
            ratio = (logp.gather(2, actions) - old_logp).squeeze(2).exp()
            objective = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            value_error = (net.critic(h).squeeze(2) - target).square()
            entropy = -(logp.exp() * logp).sum(2)
            loss = (0.5 * value_error - objective - 0.005 * entropy)[valid].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 0.5)
            optimizer.step()
            entropies.append(entropy[valid].mean().item())
    return np.mean(entropies)


def train():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=1701)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--worlds", type=int, default=128)
    parser.add_argument("--horizon", type=int, default=128)
    parser.add_argument("--name", default="ac")
    args = parser.parse_args()
    if args.horizon < CHUNK or args.horizon % CHUNK:
        parser.error(f"horizon must be a positive multiple of {CHUNK}")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = Policy()
    optimizer = torch.optim.Adam(net.parameters(), lr=0.002)
    out = Path("checkpoints")
    out.mkdir(exist_ok=True)
    with open(f"ac_train_{args.name}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["iteration", "live_steps", "mean_return", "survival", "entropy"])
        for iteration in range(1, args.iterations + 1):
            batch, metrics = rollout(net, rng, args.worlds, args.horizon)
            entropy = optimize(net, optimizer, batch)
            writer.writerow([iteration, *metrics, entropy])
            if iteration % 25 == 0 or iteration == args.iterations:
                f.flush()
                print(iteration, *metrics, entropy, flush=True)
                temp = out / f"{args.name}.tmp"
                torch.save(net.state_dict(), temp)
                temp.replace(out / f"{args.name}.pt")


if __name__ == "__main__":
    train()
