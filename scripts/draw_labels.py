from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2, numpy as np, ast
root=Path(__file__).resolve().parents[1]
src=root/'data/detection'
out=root/'reports/annotated'
names=ast.literal_eval((src/'data.yaml').read_text().split('names: ')[1].strip())
colors=[(80,224,90),(30,230,255),(255,215,50),(80,70,255),(225,90,235),(20,145,255)]
def draw(p):
    im=cv2.imread(str(p))
    H,W=im.shape[:2]
    boxes=[]
    for line in (p.parents[1]/'labels'/f'{p.stem}.txt').read_text().splitlines():
        i,x,y,w,h=map(float,line.split())
        a,b,c,d=np.rint([(x-w/2)*W,(y-h/2)*H,(x+w/2)*W,(y+h/2)*H]).astype(int)
        i=int(i)
        cv2.rectangle(im,(a,b),(c,d),colors[i],2,cv2.LINE_AA)
        boxes.append((a,b,d,i))
    used=[]
    for a,b,d,i in boxes:
        font=cv2.FONT_HERSHEY_SIMPLEX
        scale=.51 if len(boxes)<10 else .4
        w,h=cv2.getTextSize(names[i],font,scale,1)[0]
        w+=10
        h+=10
        x=max(0,min(W-w-1,a))
        for y in (b-h,b,d-h,d):
            if 0<=y<H-h and all(abs(x-u)>=max(w,v) or abs(y-t)>=h for u,t,v in used):break
        else:y=max(0,min(H-h-1,b))
        used.append((x,y,w))
        cv2.rectangle(im,(x,y),(x+w,y+h),colors[i],-1)
        cv2.putText(im,names[i],(x+5,y+h-6),font,scale,(12,12,12),1,cv2.LINE_AA)
    target=out/p.parents[1].name/p.name
    if not cv2.imwrite(str(target),im,[cv2.IMWRITE_JPEG_QUALITY,92]):raise IOError(target)
    return [i for a,b,d,i in boxes]
samples={}
total=0
for split in ['test','valid','train']:
    (out/split).mkdir(parents=True,exist_ok=True)
    files=sorted((src/split/'images').glob('*.jpg'))
    with ThreadPoolExecutor(6) as pool:
        for p,ids in zip(files,pool.map(draw,files)):
            total+=len(ids)
            if len(ids)==1:samples.setdefault(ids[0],out/split/p.name)
    assert len(list((out/split).glob('*.jpg')))==len(files)
    print(split,len(files),total,flush=True)
    if len(samples)==6:
        tiles=[cv2.resize(cv2.imread(str(samples[i])),(420,420),interpolation=cv2.INTER_AREA) for i in range(6)]
        assert cv2.imwrite(str(out/'preview.jpg'),np.vstack([np.hstack(tiles[:3]),np.hstack(tiles[3:])]))
        (out/'samples.txt').write_text('\n'.join(str(samples[i]) for i in range(6)))
assert total==18858
