from pathlib import Path
import cv2, numpy as np, re, hashlib, csv
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor

root=Path(__file__).resolve().parents[1]
out=root/'data'
det=Path('C:/fruit')
cls=Path.home()/'Downloads/archive/dataset'
names=['Fresh Apple','Fresh Banana','Fresh Orange','Rotten Apple','Rotten Banana','Rotten Orange']
classes=['freshapples','freshbanana','freshoranges','rottenapples','rottenbanana','rottenoranges']
files=sorted(det.glob('*/images/*.jpg'))+sorted(cls.glob('*/*/*.png'))
assert len(files)==20064
def source(p):
    s=p.stem.split('.rf.')[0].lower()
    s=re.sub(r'^(rotated_by_\d+|saltandpepper|translation|vertical_flip)_','',s)
    s=re.sub(r'_(jpg|jpeg|png)$','',s)
    return re.sub('[^a-z0-9]','',s)
def fingerprint(p):
    b=p.read_bytes()
    im=cv2.imdecode(np.frombuffer(b,np.uint8),0)
    d=cv2.dct(cv2.resize(im,(32,32),interpolation=cv2.INTER_AREA).astype('float32'))[:8,:8]
    return hashlib.sha256(b).hexdigest(),int.from_bytes(np.packbits(d>np.median(d)).tobytes(),'big')
parents=list(range(len(files)))
def group(i):
    while parents[i]!=i:
        parents[i]=parents[parents[i]]
        i=parents[i]
    return i
def join(i,j):
    a,b=group(i),group(j)
    parents[max(a,b)]=min(a,b)
buckets=defaultdict(list)
origins={}
with ThreadPoolExecutor(8) as pool:
    hashes=list(pool.map(fingerprint,files))
for i,p in enumerate(files):
    join(i,origins.setdefault(source(p),i))
    h=hashes[i][1]
    # Five disjoint blocks guarantee a shared block at Hamming distance <=4.
    for shift in range(0,64,13):
        bucket=buckets[shift,(h>>shift)&8191]
        for j in bucket:
            if (h^hashes[j][1]).bit_count()<=4:join(i,j)
        bucket.append(i)
groups=defaultdict(list)
for i in range(len(files)):groups[group(i)].append(i)
def old(i):return files[i].parents[1].name
print('groups',len(groups),'mixed before',sum(len(set(map(old,v)))>1 for v in groups.values()),flush=True)
splits={}
# Balance each task and class by assigning whole connected components.
features=np.zeros((len(files),14))
for i,p in enumerate(files):
    if p.suffix=='.png':
        features[i,6+classes.index(p.parent.name)]=1
        features[i,13]=1
    else:
        for row in (p.parents[1]/'labels'/(p.stem+'.txt')).read_text().splitlines():
            features[i,int(row.split()[0])]+=1
        features[i,12]=1
target=np.array([.70,.15,.15])[:,None]*features.sum(axis=0)
current=np.zeros_like(target)
vectors={g:features[ids].sum(axis=0) for g,ids in groups.items()}
for g,v in sorted(vectors.items(),key=lambda pair:-np.linalg.norm(pair[1]/target[0])):
    cost=(((current+v-target)**2-(current-target)**2)/target**2)
    cost[:,12:]*=4
    idx=cost.sum(axis=1).argmin()
    current[idx]+=v
    splits[g]=['train','valid','test'][idx]
print(current,flush=True)
print(Counter((p.suffix,splits[group(i)]) for i,p in enumerate(files)),flush=True)
def write(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_bytes()!=b:raise ValueError(p)
    else:p.write_bytes(b)
def boxes(p):
    rows=[]
    polygons=0
    for line in p.read_text().splitlines():
        c,*a=line.split()
        v=list(map(float,a))
        if len(v)!=4:
            assert len(v)>=6 and len(v)%2==0
            x,y=v[::2],v[1::2]
            v=[(max(x)+min(x))/2,(max(y)+min(y))/2,max(x)-min(x),max(y)-min(y)]
            polygons+=1
        x,y,w,h=v
        assert int(c) in range(6) and w>0 and h>0 and min(x-w/2,y-h/2,1-x-w/2,1-y-h/2)>=-1e-6
        rows.append(c+' '+' '.join(format(q,'.10g') for q in v))
    return list(dict.fromkeys(rows)),polygons
seen=set()
counts=Counter()
with (root/'reports/manifest.csv').open('w',newline='',encoding='utf8') as f:
    log=csv.writer(f)
    log.writerow(['source','sha256','phash','group','old','split','status','polygons','destination'])
    for i,p in enumerate(files):
        g=group(i)
        s=splits[g]
        sha,h=hashes[i]
        key=(p.suffix,sha)
        status='keep'
        n=0
        if p.suffix=='.jpg':
            label=p.parents[1]/'labels'/(p.stem+'.txt')
            rows,n=boxes(label)
            if not rows:
                status='review'
                dest=out/'review'/old(i)/p.name
            else:
                dest=out/'detection'/s/'images'/p.name
                if key not in seen:write(dest.parents[1]/'labels'/label.name,('\n'.join(rows)+'\n').encode())
        else:
            assert p.parent.name in classes
            dest=out/'classification'/s/p.parent.name/p.name
            if s!='train' and not p.name.startswith('Screen'):status='exclude_transform'
        if status=='keep' and key in seen:status='duplicate'
        if status=='keep':seen.add(key)
        if status in ['keep','review']:write(dest,p.read_bytes())
        counts[p.suffix,status,s]+=1
        log.writerow([p,sha,hex(h),g,old(i),s,status,n,dest.relative_to(root) if status in ['keep','review'] else ''])
print(counts)
base=out/'detection'
write(base/'data.yaml',(f'path: {base.as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 6\nnames: {names}\n').encode())
