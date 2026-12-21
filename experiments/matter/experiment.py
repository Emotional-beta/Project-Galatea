"""Run from this directory with python -B experiment.py. Only local results/ is written."""
import csv
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from sheet import conductance, contacts, crystal, render, series, stock
from elastic import shear
from witness import find_pair

OUT = Path(__file__).resolve().parent / "results"
GROUPS = [(16,11000,256), (8,21000,128), (32,31000,128)]


def stiffness(z):
    k = shear(np.sign(z), z==-2)
    if not np.isfinite(k) or k < 0:
        raise ArithmeticError("invalid stiffness")
    return 0. if k < 1e-10 else float(k)


def evaluate(z):
    g = conductance(z)
    k = stiffness(z)
    return dict(b=contacts(z), g=g, k=k, through=int(g>0),
                stiff=int(k>0), side=conductance(z.T),
                leak=conductance(z, weak=0.01))


def write_csv(file, rows):
    with (OUT / file).open("w", encoding="utf-8", newline="") as dest:
        w = csv.DictWriter(dest, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def coefficients(z):
    y,x = np.nonzero(z==-2)
    h = (x>0).astype(int)+(x<len(z)-1)
    v = (y>0).astype(int)+(y<len(z)-1)
    return dict(braces=int((h*v).sum()),horizontal=int(h.sum()), vertical=int(v.sum()))


def run(n, first, count):
    rows = []
    examples = []
    origin = np.sort(stock(n).ravel())
    for seed in range(first, first+count):
        ex = dict(seed=seed)
        for name,z in series(n, seed).items():
            assert np.array_equal(np.sort(z.ravel()), origin)
            m = evaluate(z)
            assert not (m['stiff'] and not m['through'])
            assert m['leak'] >= m['g']-1e-9
            rows.append(dict(n=n, seed=seed, method=name, **m))
            if n==16:
                ex[name] = dict(grid=render(z), **m)
        if n==16:
            examples.append(ex)
    return rows,examples


def perfect():
    rows=[]
    images=[]
    for n, first, count in GROUPS:
        for name,seeds in [('strip',[0]), ('rows',[0]), ('random',range(first, first+count))]:
            for seed in seeds:
                z = crystal(n,name,seed)
                k = stiffness(z)
                ctrl = shear(np.sign(z),np.zeros_like(z,dtype=bool))
                assert ctrl < 1e-10
                g = conductance(z)
                assert abs(g-n/(n-1)) < 1e-10
                rows.append(dict(n=n,layout=name,seed=seed,k=k,g=g,**coefficients(z)))
                if n==16 and name!='random':
                    images.append(dict(grid=render(z),g=g,k=k,b=contacts(z),**coefficients(z)))
    return rows,images


def main():
    OUT.mkdir(exist_ok=True)
    start=perf_counter()
    examples=[]
    raw=[]
    for args in GROUPS:
        r,ex = run(*args)
        raw.extend(r)
        examples.extend(ex)
        print(args,round(perf_counter()-start,2),'s',flush=True)
    write_csv("sheets.csv",raw)
    checks,layouts=perfect()
    write_csv("locked.csv",checks)
    a,b,info=find_pair()
    pair=[dict(grid=render(q),**evaluate(q)) for q in (a,b)]
    data=dict(labels={"fast":"快冷","slow":"慢冷","mixed":"持续搅动","shuffle":"慢冷后打散"},
              cases=examples,pair=pair,layouts=layouts,enumeration=info)
    (OUT / "samples.json").write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),
                                      encoding="utf-8")
    print(len(raw),len(checks),info,round(perf_counter()-start,2),'s',flush=True)


if __name__ == "__main__":
    main()
