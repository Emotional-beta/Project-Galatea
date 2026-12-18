"""Portable single-person runtime. Requires only Python and NumPy."""
import argparse
import json
from pathlib import Path
from daylife import Days,ROOT,ARMS,DAY,np

CONFIG=json.loads((ROOT/'baseline-001p-v1.json').read_text(encoding='utf8'))


def resident(arm='stable',stage='after_month'):
    if arm not in ARMS:raise ValueError(arm)
    p=Days.load(ROOT/CONFIG['files'][stage].format(arm=arm))
    assert p.ids.tolist()==[609] and p.arm==arm
    assert p.burn==CONFIG['body']['burn_per_10min'] and p.retuned
    assert p.stop_cost==CONFIG['options']['interruption_cost_if_carrying']
    assert p.stride==CONFIG['options']['walk_to_food_steps']
    assert p.sleep_tau==CONFIG['body']['sleep_decay_hours']
    return p


def main():
    cli=argparse.ArgumentParser(description='观察 609 号的下一段生活。所有时间按院子里的钟计算。')
    cli.add_argument('--arm',choices=ARMS,default='stable')
    cli.add_argument('--stage',choices=('initial','after_month'),default='after_month')
    cli.add_argument('--steps',type=int,default=DAY,help='每步十分钟')
    cli.add_argument('--load',type=Path)
    cli.add_argument('--save',type=Path)
    args=cli.parse_args()
    if args.steps<1:cli.error('至少观察一步')
    p=Days.load(args.load) if args.load else resident(args.arm,args.stage)
    if len(p.ids)!=1:cli.error('请选择一份单人存档')
    if args.save and (args.save.exists() or args.save.suffix!='.npz'):cli.error('请使用新的 .npz 文件名')
    start=p.tick
    print(f'{p.seed} 批 {p.ids[0]} 号  {p.arm}  开始体力 {p.y.energy[0]:.1f}')
    actions=('向左走','向右走','往上走','往下走','放下物品','推向左','推向右','推向上','推向下',
             '拿起物品','停留','吃青果','吃金果','睡觉','去找青果','去找金果','生命结束')
    out=p.run(args.steps)[0]
    for i,row in enumerate(out):
        act=int(row[5])
        if act==16:break
        if args.steps>24 and act not in (11,12) and not row[12] and (not i or (out[i-1,5]==13)==(act==13)):continue
        t=start+i
        suffix=f' 消化补回 {row[12]:.0f}' if row[12] else ''
        if i and out[i-1,5]==13 and act!=13:suffix=' 醒来'+suffix
        print(f'第 {t//DAY+1} 天 {(8+t//6)%24:02d}:{t%6*10:02d}  {actions[act]}  体力 {row[6]:.1f}'+suffix)
    a=out[:,5]
    print(f'进食 {np.isin(a,[11,12]).sum()} 次，找食物和吃饭共 {np.isin(a,[11,12,14,15]).sum()*10} 分钟，睡眠 {(a==13).sum()/6:.1f} 小时')
    if not p.alive[0]:print('生命已结束')
    if args.save:
        with args.save.open('xb') as f:p.save(f)


if __name__=='__main__':main()
