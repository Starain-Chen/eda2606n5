"""Repair duplicate numbering only for two distinct passive-terminal locations."""
import copy
import math

def repair_passive_pins(kind,pins,resolve,bbox):
    if kind not in {'r','c','l'} or not isinstance(pins,list) or len(pins)!=2:return pins
    if any(not isinstance(p,dict) or '__conflicting_fields__' in p or 'number' not in p for p in pins):return pins
    if str(pins[0]['number'])!=str(pins[1]['number']):return pins
    try:
        a,b=[resolve(p) for p in pins]
        if not all(math.isfinite(v) for point in (a,b) for v in point):return pins
        x1,y1,x2,y2=bbox;cx=(x1+x2)/2;cy=(y1+y2)/2
        horizontal=min(a[0],b[0])<cx-2 and max(a[0],b[0])>cx+2 and abs(a[1]-b[1])<=5 and y1-5<=a[1]<=y2+5 and y1-5<=b[1]<=y2+5
        vertical=min(a[1],b[1])<cy-2 and max(a[1],b[1])>cy+2 and abs(a[0]-b[0])<=5 and x1-5<=a[0]<=x2+5 and x1-5<=b[0]<=x2+5
        if not (horizontal or vertical):return pins
        if any(not (x1-40<=x<=x2+40 and y1-40<=y<=y2+40) for x,y in (a,b)):return pins
    except (ValueError,TypeError,KeyError,IndexError):return pins
    repaired=copy.deepcopy(pins)
    for i,p in enumerate(repaired,1):p['number']=str(i)
    return repaired
