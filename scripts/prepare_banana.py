from pathlib import Path
import cv2,json,yaml
from collections import Counter
root=Path(__file__).resolve().parents[1]
base=root/'data/species'
out=root/'data/banana_v3'
out.mkdir(exist_ok=True)
sel=json.loads((root/'reports/banana/selection.json').read_text())
src=base/'train/images'
files=[p for p in sorted(src.glob('*.jpg')) if p.name not in sel['hold']]
assert len(files)==4539
for folder in ['images','labels']:(out/folder).mkdir(exist_ok=True)
for name in sel['augment']:
    p=src/name
    assert p in files
    target=out/'images'/('flip_'+p.stem+'.png')
    im=cv2.imread(str(p))
    assert cv2.imwrite(str(target),cv2.flip(im,1))
    rows=[]
    for line in (base/'train/labels'/p.with_suffix('.txt').name).read_text().splitlines():
        c,x,y,w,h=line.split()
        rows.append(f'{c} {1-float(x):.10f} {y} {w} {h}')
    assert len(rows)>=2
    (out/'labels'/target.with_suffix('.txt').name).write_text('\n'.join(rows)+'\n')
    files.append(target)
counts=Counter()
for p in files:
    assert p.is_file()
    for line in (p.parents[1]/'labels'/p.with_suffix('.txt').name).read_text().splitlines():
        c,x,y,w,h=map(float,line.split())
        assert c in range(3) and w>0 and h>0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>-1e-6
        counts[int(c)]+=1
print(len(files),counts)
assert len(set(files))==4611
(out/'train.txt').write_text(''.join(p.as_posix()+'\n' for p in files))
cfg=yaml.safe_load((base/'data.yaml').read_text())
cfg['train']=(out/'train.txt').as_posix()
(out/'data.yaml').write_text(yaml.safe_dump(cfg))
