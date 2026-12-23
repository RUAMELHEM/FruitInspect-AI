from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.colors import HexColor
folder=Path(__file__).resolve().parent
for k,f in [('R','segoeui'),('B','segoeuib')]:fm.registerFont(TTFont(k,'C:/Windows/Fonts/'+f+'.ttf'))
c=Canvas(str(folder/'FruitInspect_Rapor.pdf'),pagesize=(595,842))
c.setTitle('FruitInspect AI | Deney raporu')
def label(x,y,s,z=11,f='R',color='#20372F'):
    c.setFillColor(HexColor(color));c.setFont(f,z);c.drawString(x,842-y,s)
pages=(folder/'RAPOR.md').read_text(encoding='utf-8-sig').split('\n## ')[1:]
for no,page in enumerate(pages,1):
    title,*lines=page.splitlines()
    label(40,44,'FRUITINSPECT AI     /     DENEY RAPORU',10,'B','#23704E')
    label(500,44,f'{no:02}   /   {len(pages):02}',10,'B')
    label(40,91,title,20,'B','#153E32')
    table=0
    y=127
    for line in lines:
        if not line:continue
        if line.startswith('### '):
            y+=8;label(40,y,line[4:],13,'B','#23704E');y+=24
        elif line.startswith('|'):
            if line.startswith('|---'):continue
            cells=[v.strip() for v in line.strip('|').split('|')]
            if not table:
                n=len(cells)
                widths=[max(fm.stringWidth(row.strip('|').split('|')[i].strip(),'B',10) for row in lines if row.startswith('|') and not row.startswith('|---'))+12 for i in range(n)]
                widths=[w*515/sum(widths) for w in widths]
            c.setFillColor(HexColor('#153E32' if not table else '#E4EEE3' if table%2 else '#F7F9F4'))
            c.rect(40,842-y-8,515,25,fill=1,stroke=0)
            for i,v in enumerate(cells):
                z=min(10,(widths[i]-10)/fm.stringWidth(v,'B',1))
                label(46+sum(widths[:i]),y,v,z,'B' if not table or not i else 'R','#FFFFFF' if not table else '#153E32')
            table+=1;y+=25
        else:
            table=0
            for l in simpleSplit(line,'R',11.2,515):
                label(40,y,l,11.2);y+=16
            y+=11
    if no in (3,6):
        image='comparison.png' if no==6 else 'quality_progress.png'
        c.drawImage(str(folder/image),40,62,515,210,preserveAspectRatio=True)
    print(no,y)
    assert y<809
    label(40,808,'Bilgisayar mühendisliği staj projesi     /     Görünür yüzey kusurlarının tespiti',9,'R','#49685D')
    c.showPage()
c.save()
