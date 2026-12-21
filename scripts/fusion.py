"""One inspection uses an externally verified product ID and a common clock in seconds."""
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
import json,math
cfg=json.loads((Path(__file__).resolve().parents[1]/'reports/calibration/config.json').read_text())
@dataclass(frozen=True)
class Frame:
    product:str
    camera:str
    time:float
    count:int
    species:int|None=None
    confidence:float=0
    logit:float|None=None  # defective minus healthy
    valid:bool=True

def probability(logit):
    return .5+.5*math.tanh(logit/(2*cfg['temperature']))

def classify(f):
    if not f.valid:return 'unknown'
    if f.count==0:return 'empty' if f.species is None and f.logit is None and f.confidence==0 else 'unknown'
    if f.count!=1 or f.species not in (0,1,2) or not cfg['min_conf']<=f.confidence<=1:return 'unknown'
    if f.logit is None or not math.isfinite(f.logit):return 'unknown'
    p=probability(f.logit)
    if p<=cfg['healthy']:return 'healthy'
    if p>=cfg['defective']:return 'defective'
    return 'unknown'

def decide(frames,required,product,now,live=False):
    required=tuple(required)
    unknown=('KARARSIZ','INSUFFICIENT_EVIDENCE')
    conflict=('KARARSIZ','IDENTITY_CONFLICT')
    if not required or len(set(required))!=len(required) or not product or not math.isfinite(now):return unknown
    views={k:[] for k in required}
    species=set()
    for f in frames:
        if f.camera not in views or not math.isfinite(f.time) or not 0<=now-f.time<=cfg['window_s']:continue
        if f.product!=product or f.count>1:return conflict
        if f.valid and f.count==1 and f.species is not None:species.add(f.species)
        views[f.camera].append(f)
    if len(species)>1:return conflict
    decisions=[]
    for items in views.values():
        n=5 if live else 1
        window=sorted(items,key=lambda f:f.time)[-n:]
        if len(window)!=n or len(set(f.time for f in window))!=n or any(not f.valid for f in window):
            decisions.append('unknown');continue
        votes=Counter(map(classify,window))
        threshold=3 if live else 1
        if votes['defective']>=threshold:decisions.append('defective')
        elif votes['healthy']>=threshold and not votes['defective']:decisions.append('healthy')
        elif votes['empty']==n:decisions.append('empty')
        else:decisions.append('unknown')
    if 'defective' in decisions:return ('KUSURLU','DEFECT_CONFIRMED')
    if all(x=='healthy' for x in decisions):
        if len(required)==1:return ('SINIRLI GÖRÜŞ','SINGLE_VIEW_HEALTHY')
        return ('SAĞLAM','ALL_REQUIRED_HEALTHY')
    if all(x=='empty' for x in decisions):return ('MEYVE YOK','NO_FRUIT')
    return unknown
