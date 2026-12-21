from pathlib import Path
import csv,json,cv2
import numpy as np
from collections import Counter
root=Path(__file__).resolve().parents[1]
out=root/'reports/errors'
d=root/'data/detection/valid'
names=['Fresh Apple','Fresh Banana','Fresh Orange','Rotten Apple','Rotten Banana','Rotten Orange','None']
pred=json.loads((out/'predictions.json').read_text())
data={}
def save(file,header,rows):
    with (out/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
for name,ps in pred.items():
    gt=np.loadtxt(d/'labels'/Path(name).with_suffix('.txt'),ndmin=2)
    c=gt[:,0].astype(int)
    center=gt[:,1:3]*640
    size=gt[:,3:]*320
    g=np.hstack([center-size,center+size])
    p=np.array(ps).reshape(-1,6)
    a=np.maximum(g[:,None,:2],p[None,:,:2])
    b=np.minimum(g[:,None,2:],p[None,:,2:4])
    inter=np.maximum(b-a,0).prod(2)
    iou=inter/((g[:,2:]-g[:,:2]).prod(1)[:,None]+(p[:,2:4]-p[:,:2]).prod(1)-inter)
    data[name]=g,c,p,iou
assert len(data)==920 and sum(len(v[0]) for v in data.values())==3427
def evaluate(t):
    cm=np.zeros((7,7),int)
    records=[]
    for name,(g,c,p,iou) in data.items():
        avail=set(np.flatnonzero(p[:,4]>=t))
        matched={}
        for same in [True,False]:
            for j in sorted(avail,key=lambda j:-p[j,4]):
                options=[i for i in np.flatnonzero(iou[:,j]>=.5) if i not in matched and (c[i]==p[j,5])==same]
                if options:
                    i=max(options,key=lambda i:iou[i,j])
                    matched[i]=j
                    avail.remove(j)
        for i,k in enumerate(c):
            j=matched.get(i)
            l=int(p[j,5]) if j is not None else 6
            cm[k,l]+=1
            if j is not None:reason='correct' if k==l else 'wrong_class'
            else:
                if np.any((iou[i]>=.5)&(p[:,4]>=t)):reason='shared'
                elif np.any((iou[i]>=.5)&(p[:,5]==k)):reason='low_correct'
                elif np.any((iou[i]>=.5)):reason='low_other'
                elif np.any((iou[i]>=.1)&(p[:,4]>=t)):reason='partial'
                else:reason='no_match'
            records.append((name,i,k,l,reason,j))
        for j in sorted(avail):
            l=int(p[j,5]);cm[6,l]+=1
            records.append((name,None,6,l,'extra',j))
    return cm,records
sweep=[]
for t in [.01,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7]:
    m,r=evaluate(t)
    for i in range(6):
        tp=m[i,i];fp=m[:,i].sum()-tp;fn=m[i].sum()-tp
        sweep.append([t,names[i],tp,fp,fn,round(tp/max(1,tp+fp),4),round(tp/(tp+fn),4),m[i,i%3] if i>=3 else ''])
    print(sweep[-2])
save('thresholds.csv',['threshold','class','TP','FP','FN','precision','recall','predicted_fresh_same_fruit'],sweep)
cm,rows=evaluate(.25)
print(cm)
save('matrix.csv',['true/predicted']+names,([names[i],*v] for i,v in enumerate(cm)))
def details():
    for name,i,k,l,reason,j in rows:
        g,c,p,iou=data[name]
        score=p[j,4] if j is not None else ''
        best=max(p[(iou[i]>=.5)&(p[:,5]==k),4],default='') if i is not None else ''
        yield [name,i,names[k],names[l],reason,j,score,best,iou[i,j] if i is not None and j is not None else '']
save('details.csv',['image','gt_id','true','pred','reason','pred_id','score','best_same_class_score_iou50','iou'],details())
print(Counter(r[4] for r in rows if r[2]==4))
print(Counter(r[4] for r in rows if r[3]==4))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.backends.backend_pdf import PdfPages
from collections import defaultdict
groups={Path(r['destination']).name:r['group'] for r in csv.DictReader((root/'reports/manifest.csv').open(encoding='utf8')) if r['split']=='valid' and r['status']=='keep'}
density=[]
for k in range(6):
    for n in [1,2,3]:
        part=[r for r in rows if r[2]==k and min(len(data[r[0]][0]),3)==n]
        images=set(r[0] for r in part)
        density.append([names[k],str(n) if n<3 else '3+',len(images),len(set(groups[x] for x in images)),len(part),sum(r[3]==k for r in part)])
print(density[12:15])
save('density.csv',['class','all_gt_count','images','groups','gt','tp'],density)
for k in (3,4):
    subset=[r for r in rows if r[2]==k and r[3]!=k]
    print(k,Counter(groups[r[0]] for r in subset).most_common(5))
    print('fresh',Counter(groups[r[0]] for r in subset if r[3]==k-3))
print('TP',cm.trace())
def example(k,reason):
    return Counter(r[0] for r in rows if r[2]==k and r[4]==reason).most_common(1)[0][0]
cases=[next(r[0] for r in rows if r[2]==4 and r[3]==4 and len(data[r[0]][0])==1),example(4,'low_correct'),example(4,'no_match'),example(3,'wrong_class')]
save('examples.csv',['panel','image'],enumerate(cases,1))
pdf=PdfPages(out/'analiz.pdf')
plt.rcParams.update({'pdf.fonttype':42,'font.family':'DejaVu Sans','text.color':'#18304a','axes.titlecolor':'#18304a'})
fig,ax=plt.subplots(1,2,figsize=(14,6))
fig.suptitle('Çürük muz  |  68 doğrulama görüntüsü, 200 etiket kutusu',fontsize=20,weight='bold')
ax[0].bar(['1 kutu','2 kutu','3+ kutu'],[100,50,1000/151],color=['#008779','#4c7297','#c45532'])
for i,r in enumerate(density[12:15]):ax[0].text(i,100*r[-1]/r[-2]+3,f'{r[-1]} / {r[-2]}',ha='center',weight='bold')
ax[0].set(ylim=(0,116),ylabel='Yakalama oranı (%)',xlabel='Görüntüdeki toplam etiket sayısı',title='Sahne yoğunluğu  •  Güven ≥ 0,25')
v=np.array([[r[0],r[5],r[6]] for r in sweep if r[1]==names[4]])
for i,title,col in [(1,'Precision','#008779'),(2,'Recall','#c45532')]:ax[1].plot(v[:,0],v[:,i]*100,'o-',label=title,color=col)
ax[1].axvline(.25,ls='--',color='gray')
ax[1].legend();ax[1].set(xlabel='Güven eşiği',ylabel='Yüzde',title='Güven eşiğinin etkisi',ylim=(0,100))
for a in ax:a.spines[['top','right']].set_visible(False)
fig.tight_layout(pad=3)
pdf.savefig(fig);fig.savefig(out/'muz.png',dpi=120);plt.close(fig)
for idx in [0,2]:
    fig,axs=plt.subplots(2,2,figsize=(10,10))
    for h,name in enumerate(cases[idx:idx+2]):
        g,c,p,iou=data[name]
        im=cv2.cvtColor(cv2.imread(str(d/'images'/name)),cv2.COLOR_BGR2RGB)
        for j,ax in enumerate(axs[h]):
            ax.imshow(im);ax.axis('off')
            ax.set_title(['Kaynak etiketleri','Tahminler  •  güven ≥ 0,25'][j])
            for a,b,e,f,k,s in ([(*box,k,None) for box,k in zip(g,c)] if not j else [(*z[:4],int(z[5]),z[4]) for z in p if z[4]>=.25]):
                col='#00ffff' if k<3 else '#ffaf30'
                ax.add_patch(Rectangle((a,b),e-a,f-b,fill=False,edgecolor=col,lw=1.2))
                if j:ax.text(min(a,550),max(b,15),['E','M','P'][k%3]+f' {s:.2f}',size=6,color='black',backgroundcolor=col,clip_on=True)
    fig.suptitle('Turuncu = Çürük   /   Turkuaz = Sağlam     •     E = Elma, M = Muz, P = Portakal',fontsize=14)
    fig.tight_layout()
    pdf.savefig(fig);fig.savefig(out/f'cases{idx}.jpg',dpi=85);plt.close(fig)
pdf.close()

