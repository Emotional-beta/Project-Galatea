"""Bundle only shared inference code, immutable weights and 609's three life paths."""
from balance import start
from daylife import *
from zipfile import ZipFile,ZIP_DEFLATED
import tempfile
from time import perf_counter
import subprocess
import json

def main():
    manifest={}
    for arm in ARMS:
        p=start(12301,arm,.5,'bothPause')
        p.save(OUT/f'start-{arm}-609.npz')
        p=Days.load(OUT/f'start-{arm}-609.npz')
        begin=perf_counter()
        log=p.run(30*DAY)
        elapsed=perf_counter()-begin
        with np.load(OUT/f'log-bothPause-b0500-{arm}-12301.npz') as z:
            np.testing.assert_array_equal(log,z['trace'])
        q=Days.load(OUT/f'end-bothPause-b0500-{arm}-12301.npz')
        for a,b in ((p,q),(p.y,q.y)):
            for k,v in vars(a).items():
                if isinstance(v,np.ndarray) and k!='_random':
                    np.testing.assert_array_equal(v,getattr(b,k))
        size=sum(v.nbytes for a in (p,p.y) for k,v in vars(a).items() if isinstance(v,np.ndarray) and k!='_random')
        manifest[arm]=dict(seconds_30d=elapsed,array_bytes=size,
           archive_bytes=(OUT/f'end-bothPause-b0500-{arm}-12301.npz').stat().st_size)
    manifest['shared_bytes']=sum(v.nbytes for net in (weights(),future_weights(True)) for v in net.values())
    (OUT/'runtime.json').write_text(json.dumps(manifest,indent=2))
    files=[ROOT/f for f in ['resident.py','daylife.py','baseline-001p-v1.json','START.md']]
    files+=[ROOT.parent/'purpose'/f for f in ['yard.py','probe.py','touch.py','summarize_j.py']]
    files+=[ROOT.parent/'continuity'/'life.py']
    files+=[OUT/'diet.npz',OUT/'half-future.npz']
    for a in ARMS:files.extend([OUT/f'start-{a}-609.npz',OUT/f'end-bothPause-b0500-{a}-12301.npz'])
    archive=OUT/'Galatea-609.zip'
    with ZipFile(archive,'w',ZIP_DEFLATED) as z:
        for path in files:z.write(path,path.relative_to(ROOT.parent))
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(archive) as z:z.extractall(tmp)
        wd=Path(tmp)/'days'
        cmd=[sys.executable,'-X','utf8','resident.py']
        subprocess.run(cmd+['--steps','144','--save','day31.npz'],cwd=wd,check=True)
        subprocess.run(cmd+['--load','day31.npz','--steps','1'],cwd=wd,check=True)
    print(manifest,archive.stat().st_size)


if __name__=='__main__':main()
