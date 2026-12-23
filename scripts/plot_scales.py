from pathlib import Path
import csv
import matplotlib.pyplot as plt
import numpy as np
out=Path(__file__).resolve().parents[1]/'reports/scales'
with (out/'comparison.csv').open() as f:
    data={(r['mode'],r['group']):r for r in csv.DictReader(f)}
modes=['640','1280','tiles','640+tiles','640+1280']
labels=['640','1280','4 parça','640 + 4 parça','640 + 1280']
fig,axs=plt.subplots(1,2,figsize=(12,4.7))
for ax,group,title in zip(axs,['all','3+'],['Tüm doğrulama görüntüleri','En az üç etiketli kutu içeren sahneler']):
    rows=[data[m,group] for m in modes]
    assert len({r['defects'] for r in rows})==1
    y=np.arange(5)
    for j,(k,col) in enumerate([('recall','#196247'),('precision','#B16930')]):
        bars=ax.barh(y+(j-.5)*.34,[float(r[k])*100 for r in rows],.32,color=col)
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
    ax.set_yticks(y,labels)
    ax.invert_yaxis()
    ax.set_xlim(0,105)
    ax.set_title(title+'\n'+rows[0]['defects']+' kusurlu kutu',fontsize=12)
    ax.spines[['top','right','bottom']].set_visible(False)
    ax.set_xticks([])
    ax.tick_params(length=0)
fig.legend(['Yakalama (%)','Kesinlik (%)'],loc='lower center',ncol=2)
fig.suptitle('YOLOv8n + ConvNeXt-Tiny  /  Görüntü ölçeği karşılaştırması',fontweight='bold')
fig.tight_layout(rect=(0,.08,1,.97))
fig.savefig(out/'comparison.png',dpi=160)
