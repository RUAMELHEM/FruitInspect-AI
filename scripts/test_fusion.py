from fusion import Frame,decide,probability
from dataclasses import replace
a,b,c=[Frame('P',k,10,1,1,.85,-6.) for k in 'abc']
d=replace(c,logit=6.)
empty=[Frame('P',k,10,0) for k in 'abc']
tests=[
([a,b,c],'SAĞLAM'),([a,b,d],'KUSURLU'),([a,b],'KARARSIZ'),
([a,d],'KUSURLU'),(empty,'MEYVE YOK'),(empty[:2],'KARARSIZ'),
([a,b,replace(c,logit=0)],'KARARSIZ'),([a,b,replace(c,confidence=.1)],'KARARSIZ'),
([a,b,replace(d,product='Q')],'KARARSIZ'),([a,b,replace(d,species=2)],'KARARSIZ'),
([a,b,replace(d,count=2)],'KARARSIZ'),([a,b,replace(c,time=1)],'KARARSIZ'),
([a,b,replace(c,valid=False)],'KARARSIZ'),([a,b,replace(c,logit=float('nan'))],'KARARSIZ')]
for frames,expected in tests:assert decide(frames,'abc','P',10)[0]==expected
assert decide([a],'a','P',10)[0]=='SINIRLI GÖRÜŞ'
for k,expected in [(0,'SAĞLAM'),(1,'KARARSIZ'),(2,'KARARSIZ'),(3,'KUSURLU')]:
    frames=[replace(f,time=10-i*.2) for i in range(5) for f in (a,b,d if i<k else c)]
    assert decide(frames,'abc','P',10,True)[0]==expected
assert decide([a,b,c]*5,'abc','P',10,True)[0]=='KARARSIZ'
print('20 scenarios passed')
