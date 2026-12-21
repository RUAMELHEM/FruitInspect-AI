import numpy as np,json,csv
from pathlib import Path
root=Path(__file__).resolve().parents[1]
import sys
out=root/'runs'/(sys.argv[1] if len(sys.argv)>1 else 'species')
hits=[]
scores=[]
for name,boxes in json.loads((out/'predictions.json').read_text()).items():
    a=np.loadtxt(root/'data/detection/valid/labels'/Path(name).with_suffix('.txt'),ndmin=2)
    m=a[a[:,0]%3==1]
    xy=m[:,1:3]*640
    wh=m[:,3:]*320
    found=np.zeros(len(m))
    for x,y,r,b,s,k in sorted(boxes,key=lambda row:-row[4]):
        if k!=1:continue
        scores.append(s)
        if not len(m):continue
        intersect=np.maximum(0,np.minimum([r,b],xy+wh)-np.maximum([x,y],xy-wh)).prod(1)
        iou=intersect/((r-x)*(b-y)+4*wh.prod(1)-intersect)
        iou[found>0]=0
        if iou.max()>=.5:found[iou.argmax()]=s
    hits.extend((len(a),v[3]*v[4]*100,v[0],f) for v,f in zip(m,found))
n,size,k,f=np.array(hits).T
assert len(n)==1109 and sum(k==4)==200
with (out/'banana.csv').open('w',newline='') as fp:
    w=csv.writer(fp)
    w.writerow(['threshold','tp','fp','precision','recall','f1','rotten_detected','one_box','2_to_9','10_plus','area_lt_5pct','area_gte_5pct'])
    for t in [.1,.15,.2,.25,.3,.35,.4,.5]:
        ok=f>=t
        tp=int(ok.sum());p=int((np.array(scores)>=t).sum())
        row=[t,tp,p-tp,round(tp/p,3),round(tp/len(n),3),round(2*tp/(len(n)+p),3)]+[f'{sum(ok&mask)}/{sum(mask)}' for mask in [k==4,n==1,(n>=2)&(n<10),n>=10,size<5,size>=5]]
        w.writerow(row);print(row)


