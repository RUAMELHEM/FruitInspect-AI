from pathlib import Path
import numpy as np,cv2,csv
from collections import defaultdict,Counter
root=Path(__file__).resolve().parents[1]
d=root/'data/species'
out=root/'reports/banana'
out.mkdir(exist_ok=True)
groups=defaultdict(list)
records=[]
for split in ['train','valid']:
    for p in sorted((d/split/'labels').glob('*.txt')):
        a=np.loadtxt(p,ndmin=2)
        b=a[a[:,0]==1,1:]
        if not len(b):continue
        assert len(np.unique(b,axis=0))==len(b)
        xy=b[:,:2];wh=b[:,2:]
        l=xy-wh/2;r=xy+wh/2
        assert l.min()>-1e-5 and r.max()<1.00001 and wh.min()>0
        area=wh.prod(1)
        inter=np.maximum(0,np.minimum(r[:,None],r)-np.maximum(l[:,None],l)).prod(2)
        np.fill_diagonal(inter,0)
        overlap=(inter/(area[:,None]+area-inter)).max()
        row=[split,p.stem+'.jpg',len(b),round(overlap,4),round((inter/area).max(),4),round(area.min(),6),round(area.max(),6)]
        records.append(row)
        if split=='train':groups[p.stem.split('.rf.')[0]].append(row)
    rows=[r for r in records if r[0]==split]
    print(split,len(rows),sum(r[2] for r in rows),sum(r[3]>.6 for r in rows),sum(r[4]>.95 for r in rows))
print(len(groups),Counter(len(v) for v in groups.values()),sum(len(set(r[2] for r in v))>1 for v in groups.values()))
with (out/'audit.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['split','file','count','max_iou','containment','min_area','max_area']);w.writerows(records)
def grid(items,stem,cols=10,width=112):
    for start in range(0,len(items),cols*8):
        tiles=[]
        for i,r in enumerate(items[start:start+cols*8],start):
            im=cv2.imread(str(root/'reports/annotated'/r[0]/r[1]))
            im=cv2.resize(im,(width,width),interpolation=cv2.INTER_AREA)
            cv2.rectangle(im,(0,0),(48,14),(0,0,0),-1)
            cv2.putText(im,f'{i}/{r[2]}',(0,11),0,.33,(255,255,255),1,cv2.LINE_AA)
            tiles.append(im)
        tiles.extend([np.zeros_like(tiles[0])]*((-len(tiles))%cols))
        cv2.imwrite(str(out/f'{stem}{start}.jpg'),np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)]))
ordered=sorted(groups.items(),key=lambda kv:(-max(v[3] for v in kv[1]),kv[0]))
grid([max(v,key=lambda r:r[3]) for _,v in ordered],'sources')
grid(records,'all')
ids=[32,65,83,86,88,107,111,115,125,129,145,159,163,164,166,171,175,189,200,249,250,251,252]
check=[r for i in ids for r in ordered[i][1]]
grid(check,'check',8,135)
print(len(check))
import json
hold=[r[1] for i,r in enumerate(check) if i not in [2,9,12,38,43,44,45]]
augment=[max(ordered[i][1],key=lambda r:r[2])[1] for i in [1,3,4,6,8,11,13,15,19,20,21,24,25,26,27,28,30,34,35,36,37,39,40,45,46,47,48,50,54,55,56,59,60,64,66,68,69,72,73,79,80,81,82,87,89,92,94,99,100,103,104,105,106,110,112,113,117,118,122,127,131,132,141,146,147,149,152,169,174,180,186,196]]
assert not set(hold)&set(augment)
(out/'selection.json').write_text(json.dumps(dict(hold=hold,augment=augment),indent=2))
print(len(hold),len(augment))
