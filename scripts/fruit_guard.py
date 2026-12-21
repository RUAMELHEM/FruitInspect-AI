"""Reject unsupported objects before exposing fruit boxes or running the quality head."""
FRUITS = ('apple', 'banana', 'orange')
STRONG = .75
CONFIRM = .35
VETO = .85

def accept(candidate, objects, names):
    x,y,r,b,score,k = candidate
    area = (r-x)*(b-y)
    if area <= 0:
        return False
    veto = False
    confirmed = False
    for l,t,h,u,confidence,cls in objects:
        inter = max(0,min(r,h)-max(x,l))*max(0,min(b,u)-max(y,t))
        iou = inter / (area+(h-l)*(u-t)-inter)
        label = names[int(cls)]
        if label == FRUITS[int(k)]:
            if confidence >= CONFIRM and iou >= .35:
                confirmed = True
        elif confidence >= (.35 if label == "person" else VETO) and (inter/area >= .45 or iou >= .30):
            veto = True
    # A hand-held fruit may be inside a person box. Require independent
    # fruit confirmation in that case, regardless of the custom score.
    return confirmed or (not veto and score >= STRONG)

