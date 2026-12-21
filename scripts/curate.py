from quality import *
rows=list(csv.DictReader((out/'metrics.csv').open()))
train=[r for r in rows if r['split']=='train']
selected=[]
for key,sign in [('light',-1),('dark',-1),('lap',1),('impulse',-1),('same',-1),('min_side',1),('conflict',-1)]:
    top=[r for r in sorted(train,key=lambda r:sign*float(r[key])) if r not in selected][:8]
    selected.extend(top)
def grid(rows,path):
    tiles=[]
    for i,r in enumerate(rows,56 if path.stem=="extra" else 0):
        im=cv2.imread(str(root/'reports/annotated'/r['split']/r['name']))
        im=cv2.resize(im,(152,152),interpolation=cv2.INTER_AREA)
        cv2.rectangle(im,(0,0),(28,18),(0,0,0),-1)
        cv2.putText(im,str(i),(1,15),0,.5,(255,255,255),1,cv2.LINE_AA)
        tiles.append(im)
    tiles.extend([np.zeros_like(tiles[0])]*((-len(tiles))%8))
    assert cv2.imwrite(str(path),np.vstack([np.hstack(tiles[i:i+8]) for i in range(0,len(tiles),8)]))
grid(selected,out/'review.jpg')
keys={selected[i]['name'].split('.rf.')[0] for i in [0,1,8,9,10,11,12,13,14,15,27,49,51,55]}
extra=[r for r in train if r not in selected and (r['name'].split('.rf.')[0] in keys or float(r['dark'])>.50 or float(r['light'])>.65)]
print(len(extra))
for i,r in enumerate(selected+extra):
    if i<16 or i>=56:print(i,r['classes'][:10],r['dark'],r['light'],r['name'][:25])
grid(extra,out/'extra.jpg')

from collections import Counter
reasons={}
for reason,ids in {
    'washed_out':[0,1,80],
    'lost_detail':[8,9,10,11,12,13,14,15,58,59,74,75,76,77,81,82,88,91],
    'unnatural_color':[27,61,69,70,71,72],
    'box_review':[49,51,55,73]
}.items():
    for i in ids:reasons[i]=reason
review=selected+extra
assert len(review)==102
# Decisions apply only to the original reviewed filenames and order.
import hashlib
signature=hashlib.sha256('\n'.join(r['name'] for r in review).encode()).hexdigest()
if signature!='aa8118c21789331450a938aa0531a80833f67d00613eeeb88188325681fe5de6':
    raise ValueError('Review sample changed. Reinspect before applying decisions.')
with (out/'decisions.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f);w.writerow(['id','name','decision','reason','boxes'])
    for i,r in enumerate(review):
        w.writerow([i,r['name'],'hold' if i in reasons else 'keep',reasons.get(i,''),r['boxes']])
held={review[i]['name'] for i in reasons}
assert len(held)==len(reasons)
kept=[r for r in train if r['name'] not in held]
for subset in [train,kept]:
    print(len(subset),sum(int(r['boxes']) for r in subset),Counter(c for r in subset for c in r['classes'].split()))
paths=[base/'train/images'/r['name'] for r in kept]
assert all(p.exists() and (base/'train/labels'/p.with_suffix('.txt').name).exists() for p in paths)
assert len(set(paths))==len(kept)
(base/'train_v2.txt').write_text(''.join(p.as_posix()+'\n' for p in paths),encoding='utf8')
yaml=(base/'data.yaml').read_text()
assert 'train: train/images' in yaml
(base/'data_v2.yaml').write_text(yaml.replace('train: train/images','train: train_v2.txt'),encoding='utf8')


