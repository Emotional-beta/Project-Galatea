"""Hold the seam and the rest of the material apart in a mechanical readout."""
from repair import pieces, recipe, reference
from study import seeds,write,OUT
from samples import stiffness
from elastic import network_shear
from report import diff
import numpy as np


def after(seed,dose):
    w=pieces(16,8,int(seed))
    for t,sites,q in recipe(16,8,'both',dose):
        w.step(t-w.tick)
        w.apply(sites,q)
    w.step(96)
    w.apply(np.arange(w.size),0,True)
    w.step(32)
    w.check()
    return w


def probe(w,seal,restore):
    # These are virtual test fixtures. They are not sent back to the thermal model.
    x,y=w.adjacency()
    x=x.copy()
    y=y.copy()
    if seal:
        y[7]=True
    if restore:
        x[:]=True
        y[:7]=True
        y[8:]=True
    return network_shear(x,y,w.shape(w.z)==3)


def main():
    rows=[]
    ref=reference(16,8)
    for seed in seeds(6,128):
        for dose in (8,32):
            w=after(seed,dose)
            base=stiffness(w)/ref
            row=dict(seed=seed,dose=dose,base=base,
                     seam_full=probe(w,True,False)/ref,
                     rest_full=probe(w,False,True)/ref,
                     both_full=probe(w,True,True)/ref)
            assert row['seam_full']+1e-8>=base and row['rest_full']+1e-8>=base
            rows.append(row)
    write('fixtures',rows)
    blocks=[[r for r in rows if r['dose']==d] for d in (8,32)]
    for k in ('base','seam_full','rest_full','both_full'):
        print('dose 8, 32, paired difference',*[round(np.mean([r[k] for r in z]),6) for z in blocks],diff(*blocks,k,6))


if __name__=='__main__':
    main()
