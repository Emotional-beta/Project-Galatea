"""Portable single-person day-226 archives, including the optional stage learner."""
from continue_chain import ChainGrove
from world import OUT,RAW,DAY,key,np,write_csv

FEATURED=[
    (12908,283,'replay'),(12301,609,'stable'),(12301,609,'replay'),(12301,609,'change'),
    (15311,4,'change'),(12908,682,'replay'),(26707,74,'stable'),(26707,3,'stable')
]


def export(seed,who,arm):
    dest=OUT/'people'
    dest.mkdir(exist_ok=True)
    with np.load(RAW/f'end226-{key(seed,arm)}') as source:
        row,=np.flatnonzero(source['ids']==who)
    p=ChainGrove.resume(seed,arm,rows=[int(row)])
    path=dest/f'day226-{seed}-{who}-{arm}.npz'
    p.save(path)
    q=ChainGrove.load(path)
    assert q.tick==226*DAY and q.ids.tolist()==[who]
    for obj,restored in ((p,q),(p.y,q.y)):
        for k,v in vars(obj).items():
            if isinstance(v,np.ndarray):
                np.testing.assert_array_equal(v,getattr(restored,k))
    np.testing.assert_array_equal(p.run(DAY),q.run(DAY))
    for field in ('recent','when','link_count','link_score','stage_counts','stage_obs','queue'):
        np.testing.assert_array_equal(getattr(p,field),getattr(q,field))
    return dict(seed=seed,id=who,arm=arm,file=path.name,bytes=path.stat().st_size,
                original_day=226,restored_ticks=DAY,alive=int(q.alive[0]))


if __name__=='__main__':
    write_csv(OUT/'people.csv',[export(*person) for person in FEATURED])
