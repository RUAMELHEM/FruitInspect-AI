from pathlib import Path
import csv,json,random
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
out=root/'reports/calibration'
rows=[r for r in csv.DictReader((out/'scores.csv').open()) if int(r['single'])]
groups=sorted(set(r['group'] for r in rows))
random.Random(42).shuffle(groups)
fit=set(groups[:round(.7*len(groups))])
mask=np.array([r['group'] in fit for r in rows])
z=np.array([float(r['logit']) for r in rows])
y=np.array([int(r['defect']) for r in rows])
def nll(t,m):return float(np.logaddexp(0,(1-2*y[m])*z[m]/t).mean())
T=float(minimize_scalar(nll,args=(mask,),bounds=(.05,30),method='bounded').x)
p=expit(z/T)
lo=max(t for t in np.arange(0,.50,.01) if (p[mask&(y==1)]<=t).mean()<=.02)
hi=min(t for t in np.arange(51,101)/100 if (p[mask&(y==0)]>=t).mean()<=.05)
cfg=dict(temperature=T,healthy=round(float(lo),2),defective=float(hi),candidate=.25,min_conf=.25,window_s=3.,detector='species',quality='quality_only')
print(cfg)
(out/'config.json').write_text(json.dumps(cfg,indent=2))
fig,ax=plt.subplots(figsize=(7,5))
ax.plot([0,1],[0,1],':',color='gray',label='İdeal')
for label,m in [('fit',mask),('check',~mask)]:
    print(label,len(set(np.array([r['group'] for r in rows])[m])),m.sum(),nll(1,m),nll(T,m))
    for v in (0,1):
        a=p[m&(y==v)]
        print(v,len(a),sum(a<=lo),sum((a>lo)&(a<hi)),sum(a>=hi))
    if label=='check':
        for t,title in [(1,'Önce'),(T,'Sonra')]:
            prob=expit(z[m]/t)
            print('Brier',np.mean((prob-y[m])**2))
            bins=np.minimum((prob*5).astype(int),4)
            xy=[(prob[bins==i].mean(),y[m][bins==i].mean()) for i in np.unique(bins)]
            ax.plot(*zip(*xy),'o-',label=title)
ax.set(xlabel='Tahmini kusur olasılığı',ylabel='Gözlenen kusurlu oranı',title='Tek ürünlü doğrulama alt grubu • 5 olasılık aralığı')
ax.legend()
fig.tight_layout();fig.savefig(out/'calibration.png',dpi=140)
with (out/'split.csv').open('w',newline='') as f:
    w=csv.writer(f);w.writerow(['name','group','subset','defect','probability'])
    for r,b,v in zip(rows,mask,p):w.writerow([r['name'],r['group'],'fit' if b else 'check',r['defect'],v])
