import sys,csv,uuid,httpx
from pathlib import Path
root=Path(__file__).resolve().parents[1]
assets=Path(sys.executable).parent/'Lib/site-packages/ultralytics/assets'
session=uuid.uuid4().hex
client=httpx.Client(base_url='http://127.0.0.1:8177',headers={'X-FruitInspect':'1'},timeout=30)
assert client.get('/api/status').json()['stage']=='ready'
def check(p,live=True):
    r=client.post('/api/analyze',params=dict(session=session,live=live,save=False),files={'file':(p.name,p.read_bytes())}).raise_for_status().json()
    print(p.name[:12],r['frames'],r['fruit'],r['count'],r['status'])
    return r
for p in [assets/'bus.jpg',assets/'zidane.jpg']:
    r=check(p,False)
    assert r['fruit'] is None and not r['boxes'] and r['prob'] is None
rows=list(csv.DictReader((root/'reports/guard.csv').open()))
for k in range(3):
    file=next(x['file'] for x in rows if x['accepted']=='True' and int(float(x['class']))==k)
    p=root/'data/detection/valid/images'/file
    assert check(p,False)['fruit']==k
for i in range(5):
    r=check(p)
    assert r['fruit']==(None if i<2 else 2)
for i in range(5):
    r=check(assets/'zidane.jpg')
    assert r['fruit'] is None and not r['boxes'] and r['status'] in ['empty','unknown']
assert r['status']=='empty'

