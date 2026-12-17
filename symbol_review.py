"""Image-local symbol audit selection; no dataset identifiers or reference answers."""
import copy
import re
import os


def trusted_observation(cid,records):
    peers=[r for r in records or [] if r['id']==cid]
    if any(100000<=r['quality']<200000 and r['component']['type']=='box' and r['component'].get('Name') not in (None,cid) for r in peers):return True
    peers=[r['component'] for r in peers if r['quality']<100000]
    if len(peers)<2 or any(p['type'] not in {'r','c'} or not p.get('value') for p in peers):return False
    a=peers[0]
    return all(all(p[k]==a[k] for k in ('type','Name','value')) and max(abs(x-y) for x,y in zip(p['bbox'],a['bbox']))<=8 for p in peers)


def port_review_jobs(image):
    from vision import masks
    from symbol_geometry import port_shapes
    jobs=[];w,h=image.size
    for s in port_shapes(*masks(image)):
        b=s['bbox'];crop=[max(0,b[0]-90),max(0,b[1]-90),min(w,b[2]+90),min(h,b[3]+90)]
        jobs.append((crop,{'mode':'ports','shape':s}))
    return jobs


def review_jobs(result, size, records=None):
    w,h=size
    components=result['components']
    targets=[]
    votes={}
    for r in records or []:
        if r['quality']<100000:votes.setdefault(r['id'],[]).append(r['component'])
    for cid,c in components.items():
        if c['type']=='box' and trusted_observation(cid,records):continue
        kind=c['type']
        if kind=='switch' and len(result['pins'].get(cid,{}))>=8:continue
        uncertain=False
        if kind in {'r','c'}:
            b=c['bbox'];ww=max(1,b[2]-b[0]);hh=max(1,b[3]-b[1])
            if kind=='r' and min(ww,hh)/max(ww,hh)>.62:uncertain=True
            peers=votes.get(cid,[])
            if len({str(p.get('value')) for p in peers})>1:uncertain=True
            for p in peers:
                a=p['bbox']
                if abs((a[0]+a[2]-b[0]-b[2])/2)>25 or abs((a[1]+a[3]-b[1]-b[3])/2)>25:uncertain=True
            for oid,other in components.items():
                if oid==cid or other['type'] not in {'r','c'}:continue
                a=other['bbox'];inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
                if inter/(ww*hh)>.35:uncertain=True
            if not c.get('value'):uncertain=True
            neighbors=sum(1 for oid,d in components.items() if oid!=cid and d['type'] in {'r','c'}
                          and abs((d['bbox'][0]+d['bbox'][2]-b[0]-b[2])/2)<220
                          and abs((d['bbox'][1]+d['bbox'][3]-b[1]-b[3])/2)<160)
            if neighbors>=3:uncertain=True
        if kind in {'led','d','switch','l'} or (kind=='box' and (c.get('Name')==cid or re.match(r'^(USB|J|H|CN|P)\d',cid))) or uncertain:
            targets.append(cid)
    # A nearby cluster is read together to disambiguate adjacent labels.
    groups=[]
    for cid in targets:
        kind=components[cid]['type']
        b=components[cid]['bbox'];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
        for g in groups:
            if abs(cx-g[0])<(240 if kind=='led' else 160) and abs(cy-g[1])<130 and len(g[2])<6:
                g[2].append(cid);break
        else:groups.append((cx,cy,[cid]))
    jobs=[]
    for _,_,ids in groups:
        boxes=[components[c]['bbox'] for c in ids]
        crop=[max(0,min(b[0] for b in boxes)-200),max(0,min(b[1] for b in boxes)-150),
              min(w,max(b[2] for b in boxes)+200),min(h,max(b[3] for b in boxes)+150)]
        jobs.append((crop,{'mode':'symbols','ids':ids,'types':{cid:components[cid]['type'] for cid in ids}}))
    return jobs


def accept_review(records, focus, previous, observations=None):
    """Keep an audit within its requested symbols; preserve precise IC pin geometry."""
    accepted=[]
    for r in records:
        cid=r['id']
        if cid not in focus['ids'] or cid not in previous['components']:continue
        old=previous['components'][cid];c=r['component']
        if c['type']!=old['type']:continue
        a=old['bbox'];b=c['bbox']
        if abs((a[0]+a[2]-b[0]-b[2])/2)>250 or abs((a[1]+a[3]-b[1]-b[3])/2)>250:continue
        if c['type'] in {'r','c'}:
            votes=[p['component']['bbox'] for p in observations or [] if p['id']==cid and p['quality']<100000]
            if len(votes)>=2 and all(max(abs(x-y) for x,y in zip(v,a))<=8 for v in votes):
                if abs((a[0]+a[2]-b[0]-b[2])/2)>25 or abs((a[1]+a[3]-b[1]-b[3])/2)>25:continue
        r=copy.deepcopy(r)
        if os.environ.get('LLM_AUDIT_REUSE_PINS','0')=='1':
            r['pins']=copy.deepcopy(previous['pins'].get(cid,{}))
        if c['type']=='box':
            r['pins']=copy.deepcopy(previous['pins'].get(cid,{}))
            r['component']['bbox']=a
            if not r['component'].get('Name'):r['component']['Name']=old['Name']
        if c['type']=='switch':r['component']['value']=old['value']
        r['quality']+=200000
        accepted.append(r)
    return accepted
