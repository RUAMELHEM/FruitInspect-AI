from pathlib import Path
import csv,httpx,uuid
root=Path(__file__).resolve().parents[1]
row=[r for r in csv.DictReader((root/'reports/guard.csv').open()) if float(r['class'])==0 and r['accepted']=='True'][0]
image=(root/'data/detection/valid/images'/row['file']).read_bytes()
with httpx.Client(base_url='http://127.0.0.1:8176',headers={'X-FruitInspect':'1'},timeout=30) as client:
    for keys,expected in [(['front'],'unknown'),(['left','front'],'unknown'),(['left','front','right'],'healthy')]:
        sid=uuid.uuid4().hex
        for i in range(5):
            r=client.post('/api/live',params={'session':sid},files={k:('a.jpg',image) for k in keys})
            r.raise_for_status()
        print(keys,r.json()['status'],r.json()['reason'])
        assert r.json()['status']==expected

