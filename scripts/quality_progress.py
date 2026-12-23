"""Refresh the validation chart from completed epochs, including active runs."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

root=Path(__file__).resolve().parents[1]
fig,axes=plt.subplots(1,2,figsize=(12,5))
names={'only':'ResNet18','mobilenet_v3_large':'MobileNetV3 Large','efficientnet_b0':'EfficientNet-B0','resnet50':'ResNet50','convnext_tiny':'ConvNeXt Tiny'}
for name,color in zip(names,['#193D32','#C45B31','#3865AC','#8762A0','#648B71']):
    path=root/'runs'/('quality_'+name)/'metrics.csv'
    if not path.exists():continue
    with path.open() as src:rows=list(csv.DictReader(src))
    if not rows:continue
    for ax,key in zip(axes,['box_macro_f1','box_recall']):
        ax.plot([int(r['epoch']) for r in rows],[float(r[key]) for r in rows],'.-',color=color,label=names[name])
for ax,title in zip(axes,['Makro F1','Kusurlu meyve yakalama oranı']):
    ax.set_title(title)
    ax.set_xlabel('Eğitim turu')
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=.2)
    ax.spines[['right','top']].set_visible(False)
fig.suptitle('FruitInspect AI  /  Etiketli meyve kutularında doğrulama',fontweight='bold')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=5)
fig.tight_layout(rect=(0,.08,1,.97))
fig.savefig(root/'reports/quality_progress.png',dpi=150)
