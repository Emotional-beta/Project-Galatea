"""003-G supplementary readout of the two textures on the same frozen trials."""
import argparse

from g_probe import (CFG, F, OUT, LOSS, P, REPAIR, accept, batches, collapse,
                     indices, np, output, readnp, recovery, token)


def paired_curves(z, g):
    r,h = g['r'],g['h']
    np.testing.assert_array_equal([r,h,g['kind'],g['phase']],
                                  np.indices((len(z['ids']),2,2,3)).reshape(4,-1))
    meal = z['body_value'][r,24,None]
    side = z['desk_left'][r,None]
    draw = g['u'][r,None]
    forecast = g['forecast'][:,LOSS:,:,P].astype(float)
    same = g['mark']==g['other']
    curves = {}
    for channel,index,label in ((1,h,'mark'),(0,1-h,'other')):
        np.testing.assert_array_equal(g[label],z['textures'][r,index])
        memory = z['memory'][r,h,index,None,:]
        belief = forecast[:,:,channel]
        np.testing.assert_array_equal(belief,g['pred' if channel else 'second'])
        values = {'pred':belief}
        for k in CFG['late_routes']:
            prob,picked,_ = accept(belief,meal,k,side,memory,draw)
            values[f'k{k}'] = prob
            values[f'choice{k}'] = picked.astype(float)
        for key,x in values.items():
            if channel:
                np.testing.assert_array_equal(x,g[key])
                if not key.startswith('choice'):
                    np.testing.assert_array_equal(recovery(x),g['recovery_'+key])
                curves[key] = [x]
            else:
                np.testing.assert_array_equal(x[same],curves[key][0][same])
                curves[key].append(x)
    return curves


def measures(x):
    yield 'before',x[:,0]
    yield 'after',x[:,1]
    yield 'drop',x[:,0]-x[:,1]
    for i in range(1,REPAIR+1):
        yield f'plus{i}',x[:,1+i]
    steps = recovery(x)
    yield 'no_drop',steps==0
    for i in range(1,REPAIR+1):
        yield f'back{i}',steps==i
    yield 'unrecovered',steps>REPAIR


def statistics(z,curves):
    same = z['textures'][:,0]==z['textures'][:,1]
    score = {}
    for metric,(target,other) in curves.items():
        direct = dict(measures(target))
        spill = dict(measures(other))
        if metric.startswith('choice'):
            for data,x in ((direct,target),(spill,other)):
                data['leave'] = (x[:,0]==1)&(x[:,1]==0)
                data['enter'] = (x[:,0]==0)&(x[:,1]==1)
        for point,x in direct.items():
            a,b = collapse(x),collapse(spill[point])
            for effect,v in (('direct',a),('spill',b),('gap',a-b)):
                block,spread = v.T
                for order,y in (('block',block),('spread',spread),('contrast',block-spread),
                                ('pooled',(block+spread)/2)):
                    key = f'{effect}_{metric}_{point}_{order}'
                    score[key] = y
                    score['separable_'+key] = np.where(same,np.nan,y)
                    score['overlap_'+key] = np.where(same,y,np.nan)
    return score


def process(seed,arm):
    name = token(seed,arm)
    z,g = readnp(F/'assay'/name),readnp(OUT/'assay'/name)
    indices(seed,z['ids'],g['ids'])
    np.testing.assert_array_equal(z['group'],g['group'])
    return z['ids'],z['group'],statistics(z,paired_curves(z,g))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage',choices=['initial','all'])
    stage = parser.parse_args().stage
    reports = {job:process(*job) for job in batches(stage)}
    output(reports,stage,OUT,'g-transfer',CFG,details=False)
