from pathlib import Path
import csv
from collections import Counter
from PIL import Image
import numpy as np
root=Path(__file__).resolve().parents[1]
out=root/'reports/eda'
out.mkdir(exist_ok=True)
d=root/'data/detection'
splits=['train','valid','test']
labels=['Eğitim','Doğrulama','Test']
classes=['freshapples','freshbanana','freshoranges','rottenapples','rottenbanana','rottenoranges']
names=['Sağlam elma','Sağlam muz','Sağlam portakal','Çürük elma','Çürük muz','Çürük portakal']
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def save(name,header,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(header);w.writerows(rows)
metrics={(r['split'],r['name']):r for r in read(root/'reports/quality/metrics.csv')}
counts=np.zeros((3,6),int)
original=np.zeros_like(counts)
total=np.zeros_like(counts)
sizes=Counter()
summary=[]
boxrows=[]
quality=[]
nboxes=[]
for j,s in enumerate(splits):
    files=list(map(Path,(d/'train_v2.txt').read_text(encoding='utf8').splitlines())) if j==0 else sorted((d/s/'images').glob('*.jpg'))
    assert len(files)==[4588,920,902][j]
    nb=[]
    for p in files:
        with Image.open(p) as im: sizes[im.size]+=1
        m=metrics[s,p.name]
        lines=(d/s/'labels'/p.with_suffix('.txt').name).read_text().splitlines()
        assert len(lines)==int(m['boxes'])
        nb.append(len(lines))
        if not j:quality.append([float(m[k]) for k in ['dark','light','impulse','lap']])
        for l in lines:
            c,x,y,w,h=map(float,l.split())
            counts[j,int(c)]+=1
            boxrows.append([s,p.name,int(c),x,y,w,h,w*h*100])
    if not j:nboxes=np.array(nb)
    for p in (root/'data/classification'/s).glob('*/*.png'):
        k=classes.index(p.parent.name)
        total[j,k]+=1
        original[j,k]+=int(p.name.startswith('Screen'))
    summary.append([s,len(files),sum(nb),sum(i==1 for i in nb),max(nb),original[j].sum(),total[j].sum()])
save('bolumler.csv',['split','images','boxes','single_box_images','max_boxes','original_png','all_png'],summary)
save('siniflar.csv',['split','class','boxes','original_png','all_png'],([s,n,counts[j,k],original[j,k],total[j,k]] for j,s in enumerate(splits) for k,n in enumerate(names)))
save('kutular.csv',['split','image','class_id','x','y','w','h','area_percent'],boxrows)
area=np.array([r[-1] for r in boxrows if r[0]=='train'])
q=np.array(quality)*[100,100,100,1]
percent=[5,25,50,75,95]
stats=[(key,*np.percentile(v,percent)) for key,v in zip(['dark_pct','light_pct','impulse_pct','laplacian','area_pct','boxes_per_image'],[*q.T,area,nboxes])]
save('yuzdelikler.csv',['metric',*percent],stats)
print(summary,counts,original,sizes.most_common(3),sep='\n')
print(np.round(np.array([r[1:] for r in stats]),3))
print('small',sum(area<1),'large',sum(area>=25),'dense',sum(nboxes>=10),sum(nboxes[nboxes>=10]))
assert len(boxrows)==18806 and original.sum()==1511 and total.sum()==9967
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FuncFormatter
navy='#122C44';teal='#007E78';red='#BF4B32';blue='#3465AD';gray='#53697B'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':navy,'axes.labelcolor':gray,'xtick.color':gray,'ytick.color':navy,'font.size':13,'pdf.fonttype':42})
def fmt(n):return f'{n:,}'.replace(',','.')
def pct(n):return ('%'+f'{n:.1f}').replace('.',',')
pdf=PdfPages(out/'Meyve_EDA.pdf')
def page(i,title,sub):
    global fig
    fig=plt.figure(figsize=(16,9),facecolor='#F7FAFC')
    fig.text(.06,.925,'MEYVE KUSUR TESPİTİ     /     VERİ ANALİZİ                                           V2',color=teal,weight='bold')
    fig.text(.94,.925,f'0{i}  /  05',ha='right',color=gray)
    fig.text(.06,.827,title,fontsize=26,weight='bold')
    fig.text(.06,.771,sub,fontsize=15,color=gray)
def chart(pos,title):
    ax=fig.add_axes(pos,facecolor='none')
    ax.set_title(title,loc='left',pad=18,weight='bold',fontsize=16)
    ax.spines[:].set_visible(False);ax.tick_params(length=0,pad=8)
    return ax
def bars(ax,labels,values,colors,formatting=fmt):
    ax.barh(labels,values,color=colors,height=.58)
    ax.invert_yaxis();ax.set_xlim(0,max(values)*1.28);ax.set_xticks([])
    for j,v in enumerate(values):ax.text(v+max(values)*.025,j,formatting(v),va='center',weight='bold')
def end(name,note):
    fig.text(.06,.082,note,fontsize=14,color=navy,weight='bold',bbox=dict(facecolor='#DFEFED',edgecolor='none',pad=14))
    pdf.savefig(fig);fig.savefig(out/name,dpi=120);plt.close(fig)
page(1,'İki görev için kaç görüntü var?','YOLO nesne tespiti için kutu etiketlerini, sınıflandırma modeli ise klasör etiketlerini kullanacak.')
for left,v,title in [(.145,[r[1] for r in summary],'YOLO  •  6.410 görüntü'),(.61,original.sum(axis=1),'Sınıflandırma  •  1.511 orijinal fotoğraf')]:
    bars(chart([left,.265,.33,.39],title),labels,v,[teal,blue,gray])
end('01_bolumler.png','Sınıflandırma eğitiminde 1.057 orijinal ve 8.456 türev var. Doğrulama ve testte yalnızca orijinaller kullanılıyor.')
page(2,'En sık görülen sınıfta 5,26 kat daha fazla kutu var','YOLO eğitim kümesi   •   4.588 görüntü   /   11.727 kutu   •   Her kutu bir etiketli bölgeyi temsil ediyor.')
bars(chart([.20,.22,.73,.46],'Sınıfa göre eğitim kutusu sayısı'),names,counts[0],[teal]*3+[red]*3)
end('02_siniflar.png','Çürük muz 738 kutuyla en az temsil edilen sınıf. Eğitim sonrasında bu sınıfın yakalama oranını ayrıca raporlayacağım.')
page(3,'Kalabalık sahneler kutu dağılımını değiştiriyor','YOLO eğitim kümesi   •   Her satır, görüntü başına düşen etiket kutusu sayısına göre bir grubu gösteriyor.')
masks=[nboxes==1,(nboxes>=2)&(nboxes<=4),(nboxes>=5)&(nboxes<=9),nboxes>=10]
for left,vals,title in [(.15,[m.sum() for m in masks],'Görüntülerin payı'),(.62,[nboxes[m].sum() for m in masks],'Kutuların payı')]:
    bars(chart([left,.25,.32,.41],title),['1 kutu','2–4 kutu','5–9 kutu','10+ kutu'],np.array(vals)*100/sum(vals),[blue,blue,blue,red],pct)
end('03_yogunluk.png','En az 10 kutulu 261 görüntü, 5.009 kutu içeriyor. Tek meyveli ve kalabalık sahnelerde başarıyı ayrı ölçmek yararlı olur.')
page(4,'Meyve kutuları görüntünün ne kadarını kaplıyor?','Tüm YOLO görüntüleri 640 × 640 piksel. Kutu alanını görüntü alanına bölerek her kutunun yüzdesini hesapladım.')
vals=np.histogram(area,bins=[0,1,5,10,25,50,100.001])[0]
bars(chart([.20,.22,.72,.46],'Alan aralığına göre eğitim kutusu sayısı'),['%1 altı','%1 – <5','%5 – <10','%10 – <25','%25 – <50','%50 ve üstü'],vals,[red]+[teal]*5)
end('04_alan.png','Ortanca kutu görüntünün %14,2’sini kaplıyor. 487 kutunun alanı %1’in altında. Bu ölçüm kusurun boyutunu göstermiyor.')
page(5,'Görüntü kalitesini nasıl taradım?','Eğitim görüntülerinde kutuların birleşim alanını ölçtüm. Çizgiler 5. ve 95. yüzdelikleri, noktalar ortancayı gösteriyor.')
for i,(title,unit) in enumerate([('Koyu piksel payı  •  gri değer < 25',pct),('Açık piksel payı  •  gri değer > 230',pct),('Gürültü adayı payı  •  medyan farkı > 80',pct),('Keskinlik göstergesi  •  Laplasyen varyansı',lambda v:fmt(round(v)))]):
    ax=chart([.065+.46*(i%2),.51-.26*(i//2),.39,.125],title)
    lo,mid,hi=np.percentile(q[:,i],[5,50,95])
    ax.set(xlim=(-hi*.09,hi*1.1),ylim=(-1,1),xticks=[],yticks=[])
    ax.plot([lo,hi],[0,0],lw=6,c='#9ACDC7',solid_capstyle='round')
    for x in [lo,hi]:
        ax.scatter(x,0,s=60,color=teal,zorder=3);ax.text(x,-.55,unit(x),ha='center')
    ax.scatter(mid,0,s=140,color=red,zorder=4);ax.text(mid,.45,unit(mid),ha='center',weight='bold',color=red)
end('05_kalite.png','Bu göstergeler inceleme için aday seçmeye yarıyor. Örneğin yüksek Laplasyen varyansı gürültüden de kaynaklanabilir.')
pdf.close()
