import csv,matplotlib.pyplot as plt
from pathlib import Path
root=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,2,figsize=(13,5))
for ax,field,t in zip(axes,['recall','rotten_detected'],['Tüm muzlar (1.109 kutu)','Çürük etiketli muzlar (200 kutu)']):
    for run,title,color in [('species','YOLOv8n','#465984'),('banana_v3','YOLOv8n + veri değişikliği','#b64a20'),('banana_s','YOLOv8s','#008471')]:
        rows=list(csv.DictReader((root/'runs'/run/'banana.csv').open()))
        ax.plot([float(r['threshold']) for r in rows],[100*float(r[field]) if field=='recall' else int(r[field].split('/')[0])/2 for r in rows],'o-',label=title,color=color)
    ax.axvline(.25,color='gray',ls='--')
    ax.set(title=t,xlabel='Güven eşiği',ylabel='Muz olarak yakalanan kutular (%)',ylim=(0,100))
    ax.legend(fontsize=9)
fig.suptitle('Doğrulama kümesinde tür tespiti   •   IoU ≥ 0,50',fontsize=16)
fig.tight_layout()
fig.savefig(root/'reports/banana/comparison.png',dpi=150)
