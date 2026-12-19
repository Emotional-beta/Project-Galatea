"""List the large local records separately from resumable checkpoints."""
import csv
from hashlib import file_digest
import sys

from echo import OUT

FOLDERS=('life','paired','forward','audit','birth','people','compact','daily','next')
INDEX=OUT/'records.csv'


def items():
    for folder in FOLDERS:
        for f in sorted((OUT/folder).rglob('*.npz')):
            with f.open('rb') as stream:
                mark=file_digest(stream,'sha256').hexdigest()
            yield dict(file=f.relative_to(OUT).as_posix(),bytes=str(f.stat().st_size),sha256=mark)


if __name__=='__main__':
    records=list(items())
    if '--check' in sys.argv:
        with INDEX.open(encoding='utf-8-sig',newline='') as src:
            assert list(csv.DictReader(src))==records
    else:
        with INDEX.open('w',encoding='utf-8-sig',newline='') as dest:
            table=csv.DictWriter(dest,fieldnames=records[0].keys())
            table.writeheader()
            table.writerows(records)
    print(len(records),'npz files',sum(int(r['bytes']) for r in records),'bytes')
