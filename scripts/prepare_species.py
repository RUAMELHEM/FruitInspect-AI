from pathlib import Path
from collections import Counter
import yaml,shutil
root=Path(__file__).resolve().parents[1]
src=root/'data/detection'
dst=root/'data/species'
cfg=yaml.safe_load((src/'data_v2.yaml').read_text())
for split,files in [('train',list(map(Path,(src/cfg['train']).read_text().splitlines()))),('valid',sorted((src/cfg['val']).glob('*.jpg')))]:
    assert len(files)==len(set(files))=={'train':4588,'valid':920}[split]
    images=dst/split/'images'
    labels=dst/split/'labels'
    for folder in (images,labels):folder.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    for p in files:
        assert p.parent==src/split/'images'
        img=images/p.name
        if not img.exists():shutil.copyfile(p,img)
        assert img.read_bytes()==p.read_bytes()
        name=p.with_suffix('.txt').name
        original=(src/split/'labels'/name).read_text().splitlines()
        converted=[]
        for line in original:
            k,box=line.split(' ',1)
            assert int(k) in range(6)
            c=int(k)%3
            counts[c]+=1
            converted.append(f'{c} {box}')
        assert len(set(converted))==len(original)>0
        target=labels/name
        content='\n'.join(converted)+'\n'
        if not target.exists():target.write_text(content)
        assert target.read_text()==content
    assert set(images.glob('*.jpg'))=={images/p.name for p in files}
    assert len(list(labels.glob('*.txt')))==len(files)
    print(split,len(files),counts,flush=True)
(dst/'data.yaml').write_text(yaml.safe_dump(dict(path=dst.as_posix(),train='train/images',val='valid/images',nc=3,names=['Apple','Banana','Orange'])))
