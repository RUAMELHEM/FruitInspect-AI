from pathlib import Path
import csv,hashlib
from collections import Counter
root=Path(__file__).resolve().parents[1]
rows=list(csv.DictReader((root/'reports/manifest.csv').open(encoding='utf8')))
assert len(rows)==20064
seen={}
counts=Counter()
groups={}
for r in rows:
    if r['status']=='exclude_transform':continue
    p=root/r['destination']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
    if r['status']=='review':
        assert not (Path(r['source']).parents[1]/'labels'/(p.stem+'.txt')).read_text().strip()
        counts['review']+=1
        continue
    assert r['sha256'] not in seen
    seen[r['sha256']]=p
    assert groups.setdefault(r['group'],r['split'])==r['split']
    assert r['split']==p.parents[1].name
    counts[p.suffix,r['split']]+=1
    if p.suffix=='.jpg':
        lines=(p.parents[1]/'labels'/(p.stem+'.txt')).read_text().splitlines()
        assert lines
        for l in lines:
            c,x,y,w,h=map(float,l.split())
            assert c in range(6) and w>0 and h>0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-1e-6
            counts['boxes']+=1
for task,ext in [('classification','png'),('detection','jpg')]:
    assert set((root/'data'/task).rglob('*.'+ext))=={p for p in seen.values() if p.suffix=='.'+ext}
assert len(list((root/'data/detection').glob('*/labels/*.txt')))==6441
print(counts,len(groups))

d=root/'data/detection'
if (d/'data_v2.yaml').exists():
    files=(d/'train_v2.txt').read_text(encoding='utf8').splitlines()
    with (root/'reports/quality/decisions.csv').open(encoding='utf8') as f:
        held={r['name'] for r in csv.DictReader(f) if r['decision']=='hold'}
    assert len(held)==31 and len(files)==4588
    assert set(map(Path,files))=={p for p in (d/'train/images').glob('*.jpg') if p.name not in held}
    assert (d/'data_v2.yaml').read_text()==(d/'data.yaml').read_text().replace('train: train/images','train: train_v2.txt')
    print('V2 OK')
