"""Continue one island, keeping the archived endpoint unchanged."""
import argparse
from neural import Neural
from wish import Wish,Days,OUT,NAT,ARMS,DAY,np,unpack
from pathlib import Path


def resident(version,arm,seed,idx):
    cls,folder,prefix = {'memory':(Wish,OUT,'end'),'value':(Neural,OUT,'next'),
                         'original':(Days,NAT,'end')}[version]
    p = cls.load(folder/f'{prefix}-{arm}-{seed}.npz')
    i = p.ids.tolist().index(idx)
    return p.select([i])


def resume(path):
    with np.load(path,allow_pickle=False) as f:
        cls = Neural if 'price' in f else Wish if 'frequency' in f else Days
    return cls.load(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--version',choices=('original','memory','value'),default='memory')
    ap.add_argument('--arm',choices=ARMS,default='stable')
    ap.add_argument('--seed',type=int,default=12301)
    ap.add_argument('--id',type=int,default=609)
    ap.add_argument('--steps',type=int,default=DAY)
    ap.add_argument('--load',type=Path)
    ap.add_argument('--save',type=Path)
    a = ap.parse_args()
    p = resume(a.load) if a.load else resident(a.version,a.arm,a.seed,a.id)
    if a.steps<1 or len(p.ids)!=1:
        ap.error('需要单人存档和正数步长')
    if a.save and (a.save.suffix!='.npz' or a.save.exists()):
        ap.error('请使用新的 .npz 文件名')
    begin = p.tick
    print(f'{p.ids[0]} 号 · {p.arm} · 第 {begin//DAY+1} 天开始接续')
    if isinstance(p,Wish):
        x,m = p.record(a.steps)
        for t in np.flatnonzero(np.isin(m[0,:,0],[1,3,4,5])):
            j,q = unpack(m[0,t,1])
            action = {1:'想送过去',3:'再想路线',4:'已经送到',5:'放下念头'}[m[0,t,0]]
            print(f'第 {(begin+t)//DAY+1} 天 {((begin+t)//6+8)%24:02}:{(begin+t)%6}0',
                  ('石头','木块')[j-1],f'第 {q//5+1} 行第 {q%5+1} 格',action)
    else:
        x = p.run(a.steps)
    print(f'体力 {p.y.energy[0]:.1f}，自由活动 {(x[0,:,5]<=10).sum()*10} 分钟')
    if a.save:
        p.save(a.save)


if __name__=='__main__':
    main()
