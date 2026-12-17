"""Color geometry and topology, inferred from pixels only (no GT at runtime)."""
import numpy as np
import os
from scipy import ndimage as ndi


_ROLES = None
_ADAPTIVE_ACTIVE = False


def use_roles(spec):
    """Declare the colour roles chosen for the drawing currently being refined."""
    global _ROLES
    _ROLES = spec


def default_masks(a):
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return ((r > 80) & (r > g*1.5) & (r > b*1.5),
            (g > 65) & (g > r*1.35) & (g > b*1.35))


def masks(image):
    a = np.asarray(image.convert('RGB')).astype(np.int16)
    red, green = default_masks(a)
    # The fixed red/green rule only describes one sheet family. When it sees no
    # wire ink at all the topology layer has nothing to trace, so substitute the
    # roles detected for this drawing. Colour is never trusted when the default
    # rule already found wire ink, which keeps the tuned behaviour intact.
    global _ADAPTIVE_ACTIVE
    _ADAPTIVE_ACTIVE = False
    if _ROLES is not None and green.mean() < 0.0015:
        try:
            from palette import masks_for
            symbol, wire = masks_for(a, _ROLES)
        except Exception:
            symbol = wire = None
        if symbol is not None and wire is not None and wire.mean() > 0.0008:
            _ADAPTIVE_ACTIVE = True
            return symbol, wire
    return red, green


def runs(values):
    padded = np.pad(np.asarray(values, dtype=np.int8), (1, 1))
    delta = np.diff(padded)
    return zip(np.flatnonzero(delta == 1), np.flatnonzero(delta == -1))


def snap_pins_to_wires(result, wire, radius=8):
    """Move pins onto nearby wire ink. Only used when colour rules were adapted.

    On the tuned sheet family the contacts come from red/green intersections; on an
    unfamiliar palette there is no such signal, so the model's normalised coordinates
    are all we have. Projecting them onto the traced wire recovers the connection
    point the annotation expects.
    """
    if wire is None or not wire.any():
        return 0
    points = np.argwhere(wire)
    if len(points) > 400000:
        points = points[::max(1, len(points) // 400000)]
    from scipy.spatial import cKDTree
    tree = cKDTree(points[:, ::-1].astype(np.float32))
    moved = 0
    for group in result.get('pins', {}).values():
        for pin in group.values():
            x, y = pin['point']['x'], pin['point']['y']
            distance, index = tree.query([float(x), float(y)], k=1)
            if distance <= radius:
                ny, nx = points[index]
                if (int(nx), int(ny)) != (x, y):
                    pin['point'] = {'x': int(nx), 'y': int(ny)}
                    moved += 1
    return moved


def rectangles(red):
    """Rectangles with four observed red sides, independent of model positions."""
    vertical = ndi.binary_opening(red, structure=np.ones((12, 1)))
    labels, _ = ndi.label(vertical)
    sides = []
    for sl in ndi.find_objects(labels):
        if sl is not None:
            y, x = sl
            if y.stop-y.start >= 12 and x.stop-x.start <= 5:
                sides.append((int((x.start+x.stop-1)/2), y.start, y.stop-1))
    boxes = []
    for i, (x1,y1,y2) in enumerate(sides):
        for x2,a,b in sides[i+1:]:
            if x2 < x1: xlo,xhi=x2,x1
            else: xlo,xhi=x1,x2
            if xhi-xlo < 7 or abs(a-y1)>3 or abs(b-y2)>3: continue
            top=int(round((y1+a)/2)); bottom=int(round((y2+b)/2))
            if (red[max(0,top-2):top+3,xlo:xhi+1].any(axis=0).mean() > .85 and
                red[max(0,bottom-2):bottom+3,xlo:xhi+1].any(axis=0).mean() > .85):
                box=[xlo,top,xhi,bottom]
                if box not in boxes: boxes.append(box)
    return boxes


def tips(red, green, wide=True):
    contact = red & ndi.binary_dilation(green, iterations=2)
    # Junction dots are not pin tips. Remove these before giving anchors to the model.
    blobs,_=ndi.label(red)
    for i,sl in enumerate(ndi.find_objects(blobs),1):
        if sl is None:continue
        h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
        if 3<=h<=15 and 3<=w<=15 and .5<h/w<2 and (blobs[sl]==i).mean()>.4:
            contact[sl]&=blobs[sl]!=i
    labels,_ = ndi.label(ndi.binary_dilation(contact, iterations=2))
    points=[]
    for sl in ndi.find_objects(labels):
        if sl is None: continue
        yy,xx=np.nonzero(contact[sl])
        if len(xx): points.append([int(round(xx.mean()+sl[1].start)),int(round(yy.mean()+sl[0].start))])
    if not wide:return np.asarray(points,dtype=int).reshape(-1,2)
    # Some antialiased red/green transitions contain a wider neutral rim.
    # Add only genuinely missing contacts, preserving the precise existing ones.
    extra=red & ndi.binary_dilation(green,iterations=4)
    for i,sl in enumerate(ndi.find_objects(blobs),1):
        if sl is None:continue
        h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
        if 3<=h<=21 and 3<=w<=21 and .5<h/w<2 and (blobs[sl]==i).mean()>.4:extra[sl]&=blobs[sl]!=i
    extra_labels,_=ndi.label(ndi.binary_dilation(extra,iterations=2))
    for sl in ndi.find_objects(extra_labels):
        if sl is None:continue
        yy,xx=np.nonzero(extra[sl])
        if len(xx):
            p=[int(round(xx.mean()+sl[1].start)),int(round(yy.mean()+sl[0].start))]
            if not any((p[0]-q[0])**2+(p[1]-q[1])**2<=64 for q in points):points.append(p)
    return np.asarray(points, dtype=int).reshape(-1,2)


def capacitor_boxes(red):
    boxes=[]
    for transpose in (False,True):
        mask=red.T if transpose else red
        lines=ndi.binary_opening(mask,structure=np.ones((16,1)))
        labels,_=ndi.label(lines);parts=[]
        for sl in ndi.find_objects(labels):
            if sl is None:continue
            y,x=sl;length=y.stop-y.start
            if 16<=length<=55 and x.stop-x.start<=4:parts.append(((x.start+x.stop-1)//2,y.start,y.stop-1))
        for i,(x,y1,y2) in enumerate(parts):
            for xx,a,b in parts[i+1:]:
                if not 4<=abs(x-xx)<=13 or abs(y1-a)>3 or abs(y2-b)>3:continue
                # Capacitor plates have approximately equal lengths, unlike a ground symbol.
                left,right=min(x,xx)-16,max(x,xx)+16;top,bottom=min(y1,a),max(y2,b)
                box=[left,top,right,bottom] if not transpose else [top,left,bottom,right]
                box=[max(0,box[0]),max(0,box[1]),min(red.shape[1],box[2]),min(red.shape[0],box[3])]
                if box not in boxes:boxes.append(box)
    return boxes


def ground_symbols(red, contacts):
    """Three descending parallel bars, in any orthogonal orientation."""
    found=[]
    for transpose in (False,True):
        mask=red.T if transpose else red
        opened=ndi.binary_opening(mask,structure=np.ones((1,6)))
        labels,_=ndi.label(opened);lines=[];long_lines=[]
        for sl in ndi.find_objects(labels):
            if sl is None:continue
            y,x=sl
            if y.stop-y.start<=4 and 6<=x.stop-x.start:
                line=(x.start,x.stop-1,(y.start+y.stop-1)//2)
                long_lines.append(line)
                if x.stop-x.start<=70:lines.append(line)
        # A ground's largest bar can touch an IC outline, making its connected
        # run much longer. Infer only that bar from two centered descending bars.
        extra=[]
        for b in lines:
            center=(b[0]+b[1])/2;length=b[1]-b[0]
            if length<10:continue
            for c in lines:
                gap=c[2]-b[2];short=c[1]-c[0]
                if not(3<=abs(gap)<=12 and 4<=short<.8*length and abs((c[0]+c[1])/2-center)<=2):continue
                width=2*length-short;y=b[2]-gap
                if width>70:continue
                if any(abs(a[2]-y)<=2 and a[0]<=center-width/2 and a[1]>=center+width/2 and a[1]-a[0]>1.4*width for a in long_lines):
                    extra.append((round(center-width/2),round(center+width/2),y))
        lines+=extra
        for a in lines:
            center=(a[0]+a[1])/2;length=a[1]-a[0]
            if length<16:continue
            for direction in (-1,1):
                shorter=[b for b in lines if 3<=(b[2]-a[2])*direction<=12 and abs((b[0]+b[1])/2-center)<=3 and .35*length<b[1]-b[0]<.85*length]
                for b in shorter:
                    last=[c for c in lines if 3<=(c[2]-b[2])*direction<=12 and abs((c[0]+c[1])/2-center)<=3 and 4<=c[1]-c[0]<.85*(b[1]-b[0])]
                    if not last:continue
                    c=last[0];ymin,ymax=min(a[2],c[2]),max(a[2],c[2])
                    bbox=[a[0],ymin,a[1],ymax] if not transpose else [ymin,a[0],ymax,a[1]]
                    lead=length/2
                    expected=np.array([center,a[2]-direction*lead] if not transpose else [a[2]-direction*lead,center])
                    point=expected.astype(int).tolist()
                    if len(contacts):
                        dist=np.linalg.norm(contacts-expected,axis=1);k=int(dist.argmin())
                        if dist[k]<=18:point=contacts[k].tolist()
                    if not any(sum(abs(x-y) for x,y in zip(bbox,f[0]))<10 for f in found):found.append((bbox,point))
    unique=[]
    for bbox,point in sorted(found,key=lambda f:max(f[0][2]-f[0][0],f[0][3]-f[0][1]),reverse=True):
        cx,cy=(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2
        duplicate=False
        for b,p in unique:
            if abs(cx-(b[0]+b[2])/2)<max(12,(b[2]-b[0])/2) and abs(cy-(b[1]+b[3])/2)<max(12,(b[3]-b[1])/2):
                b[:]=[min(b[0],bbox[0]),min(b[1],bbox[1]),max(b[2],bbox[2]),max(b[3],bbox[3])]
                duplicate=True;break
        if not duplicate:unique.append((bbox,point))
    return unique


def pin_slots(image,bbox):
    """Detect actual red IC stems; slot IDs encode side and visual order only."""
    red,green=masks(image);contacts=tips(red,green,wide=False)
    x1,y1,x2,y2=map(int,bbox);slots={};known=[];pending=[]
    for side in ('L','R','T','B'):
        horizontal=side in ('L','R')
        a,b=(y1,y2) if horizontal else (x1,x2)
        edge={'L':x1,'R':x2,'T':y1,'B':y2}[side]
        sign=-1 if side in ('L','T') else 1
        rows=[]
        for along in range(max(0,a+4),min((red.shape[0] if horizontal else red.shape[1])-1,b-3)):
            coords=[(edge+sign*k,along) if horizontal else (along,edge+sign*k) for k in range(3,12)]
            ok=[red[y,x] for x,y in coords if 0<=y<red.shape[0] and 0<=x<red.shape[1]]
            rows.append((along,len(ok)==9 and sum(ok)>=7))
        if not rows:continue
        for start,stop in runs([v for _,v in rows]):
            along=round((rows[start][0]+rows[stop-1][0])/2)
            possible=[]
            for x,y in contacts:
                across=x if horizontal else y;axis=y if horizontal else x
                distance=(across-edge)*sign
                if abs(axis-along)<=3 and 5<=distance<=65:possible.append((distance,[int(x),int(y)]))
            point=min(possible)[1] if possible else None
            if point:known.append(abs((point[0] if horizontal else point[1])-edge))
            pending.append((side,along,edge,sign,point))
    length=float(np.median(known)) if known else 20
    counters={}
    for side,along,edge,sign,point in pending:
        counters[side]=counters.get(side,0)+1
        if point is None:
            point=[round(edge+sign*length),along] if side in ('L','R') else [along,round(edge+sign*length)]
        slots[side+str(counters[side])]=point
    return slots


def refine(result, image):
    red,green=masks(image)
    from symbol_geometry import port_shapes,normalize_ports,extend_led_arrows,refine_diodes
    rects=rectangles(red)
    caps=capacitor_boxes(red)
    # One health check decides how far the colour geometry can be trusted: the
    # rectangles it finds are the symbols it is best at. A style it cannot read
    # yields almost none, and there every "CV says no" deletion is unreliable.
    rcbox=sum(1 for c in result['components'].values() if c['type'] in {'r','c','box','l','d','led','switch'})
    cv_supported=True if rcbox==0 else (len(rects)+len(caps))>=max(2,int(0.4*rcbox))
    shapes=port_shapes(red,green) if cv_supported else []
    model_ports=[c for c in result['components'].values() if c['type'] in {'net_input','net_output','net_short','net_bidirection'}]
    keep_model_ports=bool(model_ports) and not cv_supported
    if not keep_model_ports:
        normalize_ports(result,shapes)
    rect_types=['rect']*len(rects)+['cap']*len(caps)
    rects+=caps
    # Multi-pole switches have an enclosing frame; internal moving contacts
    # must not be mistaken for the whole component or for extra ICs.
    framed=[]
    switch_rects=rectangles(ndi.binary_closing(red,structure=np.ones((3,3)))) if any(c['type']=='switch' for c in result['components'].values()) else []
    for cid,c in list(result['components'].items()):
        if c['type']!='switch':continue
        b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        candidates=[a for a in switch_rects if min(a[2]-a[0],a[3]-a[1])>=40 and a[0]-100<=cx<=a[2]+100 and a[1]-100<=cy<=a[3]+100]
        for a in sorted(candidates,key=lambda a:((a[0]+a[2])/2-cx)**2+((a[1]+a[3])/2-cy)**2):
            slots=pin_slots(image,a)
            if len(slots)<8:continue
            distances=[abs(xy[0]-a[0]) if s[0]=='L' else abs(xy[0]-a[2]) if s[0]=='R' else abs(xy[1]-a[1]) if s[0]=='T' else abs(xy[1]-a[3]) for s,xy in slots.items()]
            lead=float(np.median(distances))
            for (s,xy),distance in zip(slots.items(),distances):
                if distance>1.8*lead:
                    if s[0]=='L':xy[0]=round(a[0]-lead)
                    if s[0]=='R':xy[0]=round(a[2]+lead)
                    if s[0]=='T':xy[1]=round(a[1]-lead)
                    if s[0]=='B':xy[1]=round(a[3]+lead)
            c['bbox']=a.copy();c['value']=None;framed.append((cid,a))
            result['pins'][cid]={f'pin_{i+1}':{'pinname':str(i+1),'point':dict(zip(('x','y'),xy))} for i,xy in enumerate(slots.values())}
            break
    for sid,a in framed:
        for cid,c in list(result['components'].items()):
            b=c['bbox']
            if cid!=sid and c['type']=='box' and a[0]-3<=b[0] and a[1]-3<=b[1] and b[2]<=a[2]+3 and b[3]<=a[3]+3:
                result['components'].pop(cid);result['pins'].pop(cid,None)
    contacts=tips(red,green)
    precise_contacts=tips(red,green,wide=False)
    refine_diodes(result,red,contacts)
    extend_led_arrows(result,red)
    yy,xx=np.mgrid[-3:4,-3:4]
    dotmask=ndi.binary_opening(red,structure=xx*xx+yy*yy<=9)
    dotlabels,_=ndi.label(dotmask);dotcenters=[];near_green=ndi.binary_dilation(green,iterations=2)
    for sl in ndi.find_objects(dotlabels):
        if sl is not None and 5<=sl[0].stop-sl[0].start<=21 and 5<=sl[1].stop-sl[1].start<=21:
            if near_green[sl].any():
                dotcenters.append(((sl[1].start+sl[1].stop-1)//2,(sl[0].start+sl[0].stop-1)//2))
    # Supply symbols are T bars. Follow their red stem to the first green
    # pixel instead of trusting a model-selected contact elsewhere in the crop.
    invalid_supplies=[];supplies=0;validated=0
    for cid,c in result['components'].items():
        if c['type'] not in {'v','vcc','vdd'}:continue
        supplies+=1
        b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        xa,ya=max(0,int(b[0])-30),max(0,int(b[1])-30)
        xb,yb=min(red.shape[1],int(b[2])+31),min(red.shape[0],int(b[3])+31)
        patch=red[ya:yb,xa:xb];choices=[];seen_bar=False
        for transpose in (False,True):
            mask=patch.T if transpose else patch
            lab,_=ndi.label(ndi.binary_opening(mask,structure=np.ones((1,10))))
            for sl in ndi.find_objects(lab):
                if sl is None:continue
                if sl[0].stop-sl[0].start>4 or not 10<=sl[1].stop-sl[1].start<=55:continue
                u=(sl[1].start+sl[1].stop-1)//2;v=(sl[0].start+sl[0].stop-1)//2
                x,y=(xa+v,ya+u) if transpose else (xa+u,ya+v)
                if any(d['type'] in {'r','c','l','box','switch'} and d['bbox'][0]-2<=x<=d['bbox'][2]+2 and d['bbox'][1]-2<=y<=d['bbox'][3]+2 for d in result['components'].values()):continue
                seen_bar=True
                for sign in (-1,1):
                    reached=None;stem=0;gap=0
                    for step in range(3,85):
                        xx,yy=(x+sign*step,y) if transpose else (x,y+sign*step)
                        if not(1<=xx<red.shape[1]-1 and 1<=yy<red.shape[0]-1):break
                        if green[yy-1:yy+2,xx-1:xx+2].any():
                            if stem>=4:reached=(xx,yy)
                            break
                        if red[yy-1:yy+2,xx-1:xx+2].any():stem+=1;gap=0
                        else:
                            gap+=1
                            if gap>3:break
                    if reached is None:
                        for qx,qy in dotcenters:
                            distance=((qx-x) if transpose else (qy-y))*sign
                            cross=abs(qy-y) if transpose else abs(qx-x)
                            if not(4<=distance<=70 and cross<=2):continue
                            n=int(distance)+1;xxs=np.rint(np.linspace(x,qx,n)).astype(int);yys=np.rint(np.linspace(y,qy,n)).astype(int)
                            if red[yys,xxs].mean()>.6:reached=(qx,qy);break
                    if reached:
                        bar=[xa+sl[0].start,ya+sl[1].start,xa+sl[0].stop-1,ya+sl[1].stop-1] if transpose else [xa+sl[1].start,ya+sl[0].start,xa+sl[1].stop-1,ya+sl[0].stop-1]
                        choices.append(((x-cx)**2+(y-cy)**2,reached,bar))
        if choices:
            validated+=1
            _,xy,bar=min(choices)
            c['bbox']=[min(bar[0],xy[0]),min(bar[1],xy[1]),max(bar[2],xy[0]),max(bar[3],xy[1])]
            result['pins'][cid]={'pin_1':{'pinname':'1','point':dict(zip(('x','y'),map(int,xy)))}}
        elif not seen_bar or max(b[2]-b[0],b[3]-b[1])>90 or any(d['type'] in {'r','c','l','box','switch','net_input','net_output'} and d['bbox'][0]-3<=cx<=d['bbox'][2]+3 and d['bbox'][1]-3<=cy<=d['bbox'][3]+3 for d in result['components'].values()):invalid_supplies.append(cid)
    supply_support=(supplies==0) or cv_supported or validated>=max(1,int(0.5*supplies))
    if supply_support:
        for cid in invalid_supplies:
            result['components'].pop(cid);result['pins'].pop(cid,None)
    changes=[]
    grounds=ground_symbols(red,contacts)
    from overlap_geometry import overlapping_grounds
    grounds+=overlapping_grounds(red,contacts)
    model_grounds=sum(1 for c in result['components'].values() if c['type']=='gnd')
    ground_support=len(grounds)>=max(2,int(0.5*model_grounds))
    if os.environ.get('CV_REPLACE_GROUNDS','1')=='1' and grounds and ground_support:
        for cid in list(result['components']):
            if result['components'][cid]['type']=='gnd':
                del result['components'][cid]
                result['pins'].pop(cid,None)
    matched_grounds=set()
    for bbox,point in (grounds if ground_support else []):
        # Center the boundary between the bars-only and full-stem conventions.
        bbox=[round((min(bbox[0],point[0])+bbox[0])/2),round((min(bbox[1],point[1])+bbox[1])/2),
              round((max(bbox[2],point[0])+bbox[2])/2),round((max(bbox[3],point[1])+bbox[3])/2)]
        cx,cy=(bbox[0]+bbox[2])/2,(bbox[1]+bbox[3])/2
        match=None;best=50
        for cid,c in result['components'].items():
            if c['type']!='gnd' or cid in matched_grounds:continue
            b=c['bbox'];distance=((cx-(b[0]+b[2])/2)**2+(cy-(b[1]+b[3])/2)**2)**.5
            if distance<best:match=cid;best=distance
        if match is None:
            match=f'GND_CV_{len(result["components"])}'
        result['components'][match]={'Name':match,'type':'gnd','value':'GND','bbox':bbox}
        result['pins'][match]={'pin_1':{'pinname':'1','point':dict(zip(('x','y'),point))}}
        matched_grounds.add(match)
        changes.append({'component':match,'action':'three-bar ground','after':bbox})
    used=set()
    # One-to-one association using overlap and center distance, bounded by box size.
    candidates=[]
    for cid,c in result['components'].items():
        if c['type'] not in {'box','r','c'}: continue
        x1,y1,x2,y2=c['bbox']; area=max(1,(x2-x1)*(y2-y1))
        for idx,b in enumerate(rects):
            if (c['type']=='c') != (rect_types[idx]=='cap'):continue
            a1,b1,a2,b2=b; ar=(a2-a1)*(b2-b1)
            inter=max(0,min(x2,a2)-max(x1,a1))*max(0,min(y2,b2)-max(y1,b1))
            iou=inter/(area+ar-inter)
            if iou>.2: candidates.append((iou,cid,idx))
    matched=set()
    for score,cid,idx in sorted(candidates,reverse=True):
        if cid in matched or idx in used: continue
        c=result['components'][cid]; old=c['bbox']; new=rects[idx]
        # Translate pins by body center displacement, then snap near color contacts.
        dx=(new[0]+new[2]-old[0]-old[2])/2
        dy=(new[1]+new[3]-old[1]-old[3])/2
        c['bbox']=new
        # Pin anchors are already absolute image coordinates. A corrected body
        # rectangle must not translate independently observed pin locations.
        changes.append({'component':cid,'action':'red rectangle','before':old,'after':new})
        matched.add(cid);used.add(idx)
    for cid,group in result['pins'].items():
        used_contacts=set()
        pool=precise_contacts if result['components'].get(cid,{}).get('type')=='box' else contacts
        for pid,p in group.items():
            if not len(pool): continue
            point=np.array([p['point']['x'],p['point']['y']])
            dist=np.linalg.norm(pool-point,axis=1)
            for idx in np.argsort(dist):
                if dist[idx]>18: break
                if int(idx) in used_contacts: continue
                used_contacts.add(int(idx)); p['point']={'x':int(pool[idx,0]),'y':int(pool[idx,1])};break
            if result['components'].get(cid,{}).get('type')=='box':
                x,y=p['point']['x'],p['point']['y']
                nearby=[q for q in dotcenters if (q[0]-x)**2+(q[1]-y)**2<=100]
                if nearby:
                    q=min(nearby,key=lambda q:(q[0]-x)**2+(q[1]-y)**2)
                    p['point']={'x':q[0],'y':q[1]}
    for cid,c in result['components'].items():
        if c['type']=='switch' and len(result['pins'].get(cid,{}))==4:
            ps=[p['point'] for p in result['pins'][cid].values()]
            xs=[p['x'] for p in ps];ys=[p['y'] for p in ps]
            if max(ys)-min(ys)>2*(max(xs)-min(xs)):
                trim=round((max(ys)-min(ys))/6)
                c['bbox']=[min(xs),min(ys)+trim,max(xs),max(ys)-trim]
        if c['type'] not in {'r','c'}:continue
        x1,y1,x2,y2=c['bbox'];cx,cy=(x1+x2)/2,(y1+y2)/2
        horizontal=x2-x1>y2-y1
        if c['type']=='c':
            patch=red[max(0,int(y1)):int(y2)+1,max(0,int(x1)):int(x2)+1]
            hp=ndi.binary_opening(patch,structure=np.ones((1,max(8,round((x2-x1)*.7))))).sum()
            vp=ndi.binary_opening(patch,structure=np.ones((max(8,round((y2-y1)*.7)),1))).sum()
            if max(hp,vp)>0:horizontal=vp>hp
        targets=[(x1,cy),(x2,cy)] if horizontal else [(cx,y2),(cx,y1)]
        expected_lead=(min(x2-x1,y2-y1)*(1.25 if c['type']=='r' else 2/3))
        expected_lead=max(8,min(45,expected_lead))
        points=[]
        for side,(x,y) in enumerate(targets):
            sign=(1 if side else -1) if horizontal else (1 if side==0 else -1)
            expected=np.array([x+sign*expected_lead,y] if horizontal else [x,y+sign*expected_lead])
            valid=[]
            for p in contacts:
                across=abs(p[1]-cy) if horizontal else abs(p[0]-cx)
                outward=(p[0]-cx)*(1 if side else -1) if horizontal else (p[1]-cy)*(1 if side==0 else -1)
                dist=float(np.linalg.norm(p-[x,y]))
                if across<=4 and outward>0 and dist<=expected_lead*1.8:valid.append((float(np.linalg.norm(p-expected)),p.tolist()))
            points.append(min(valid,key=lambda t:t[0])[1] if valid else np.rint(expected).astype(int).tolist())
        if all(p is not None for p in points) and points[0]!=points[1]:
            result['pins'][cid]={f'pin_{i+1}':{'pinname':str(i+1),'point':dict(zip(('x','y'),p))} for i,p in enumerate(points)}
    ground_points=[list(p['point'].values()) for key,group in result['pins'].items()
                   if result['components'][key]['type']=='gnd' for p in group.values()]
    cap_contacts=[list(map(int,p)) for p in contacts]+ground_points+[list(p) for p in dotcenters]
    for cid,c in result['components'].items():
        if c['type']!='c':continue
        b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2;choices=[]
        for horizontal in (False,True):
            axis,cross=(0,1) if horizontal else (1,0)
            center,middle=(cx,cy) if horizontal else (cy,cx)
            lo,hi=(b[0],b[2]) if horizontal else (b[1],b[3])
            sides=[]
            for sign,edge in [(-1,lo),(1,hi)]:
                valid=[]
                for p in cap_contacts:
                    distance=(p[axis]-edge)*sign
                    if not(5<=distance<=65 and abs(p[cross]-middle)<=10):continue
                    values=[]
                    for t in range(3,int(distance)-1):
                        along=round(edge+sign*t);x,y=(along,p[cross]) if horizontal else (p[cross],along)
                        if 1<=x<red.shape[1]-1 and 1<=y<red.shape[0]-1:values.append(red[y-1:y+2,x-1:x+2].any())
                    if len(values)>=4 and np.mean(values)>=.7:valid.append(p)
                sides.append(valid)
            for p in sides[0]:
                for q in sides[1]:
                    if abs(p[cross]-q[cross])>3:continue
                    score=abs((p[cross]+q[cross])/2-middle)*3+abs((p[axis]+q[axis])/2-center)
                    choices.append((score,p,q))
        if choices:
            _,p,q=min(choices)
            result['pins'][cid]={f'pin_{i+1}':{'pinname':str(i+1),'point':dict(zip(('x','y'),pt))} for i,pt in enumerate((p,q))}
    for cid,c in result['components'].items():
        if c['type'] in {'l','led','d'}:
            b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2;choices=[]
            local=[p.tolist() for p in contacts if b[0]-70<=p[0]<=b[2]+70 and b[1]-70<=p[1]<=b[3]+70]
            for horizontal in (True,False):
                along,cross=(0,1) if horizontal else (1,0)
                center=cx if horizontal else cy;middle=cy if horizontal else cx
                low,high=(b[0],b[2]) if horizontal else (b[1],b[3])
                for p in local:
                    if not low-70<=p[along]<center:continue
                    for q in local:
                        if not center<q[along]<=high+70 or abs(p[cross]-q[cross])>3:continue
                        if p[along]>low+12 or q[along]<high-12:continue
                        if abs((p[cross]+q[cross])/2-middle)>25:continue
                        score=abs(p[along]-low)+abs(q[along]-high)+2*abs((p[cross]+q[cross])/2-middle)
                        choices.append((score,p,q))
            if choices:
                _,p,q=min(choices)
                result['pins'][cid]={f'pin_{i+1}':{'pinname':str(i+1),'point':dict(zip(('x','y'),xy))} for i,xy in enumerate((p,q))}
        for p in result['pins'].get(cid,{}).values():
            x,y=p['point']['x'],p['point']['y']
            nearby=[q for q in dotcenters if (q[0]-x)**2+(q[1]-y)**2<=100]
            if nearby:
                q=min(nearby,key=lambda q:(q[0]-x)**2+(q[1]-y)**2);p['point']={'x':q[0],'y':q[1]}
    ground_points=[p['point'] for cid,ps in result['pins'].items() if result['components'][cid]['type']=='gnd' for p in ps.values()]
    for cid,ps in result['pins'].items():
        if result['components'][cid]['type']!='box':continue
        for p in ps.values():
            if p['pinname'] not in {'EP','EPAD'}:continue
            x,y=p['point']['x'],p['point']['y']
            for q in ground_points:
                dx,dy=q['x']-x,q['y']-y
                if min(abs(dx),abs(dy))>2 or dx*dx+dy*dy>900:continue
                n=max(abs(dx),abs(dy))+1;xs=np.rint(np.linspace(x,q['x'],n)).astype(int);ys=np.rint(np.linspace(y,q['y'],n)).astype(int)
                if red[ys,xs].mean()>.8:p['point']=dict(q);break
    for cid,c in list(result['components'].items()):
        if c['type']=='pin' and max(c['bbox'][2]-c['bbox'][0],c['bbox'][3]-c['bbox'][1])<=20:
            b=c['bbox'];x,y=(b[0]+b[2])/2,(b[1]+b[3])/2
            if any(d['type'] in {'r','c','box'} and d['bbox'][0]-3<=x<=d['bbox'][2]+3 and d['bbox'][1]-3<=y<=d['bbox'][3]+3 for d in result['components'].values()) or any((p['point']['x']-x)**2+(p['point']['y']-y)**2<=12**2 for oid,ps in result['pins'].items()
                   if oid!=cid and result['components'][oid]['type']!='pin' for p in ps.values()):
                result['components'].pop(cid);result['pins'].pop(cid,None)
        if c['type'] in {'net_input','net_output'}:
            b=c['bbox'];horizontal=b[2]-b[0]>b[3]-b[1]
            for p in result['pins'].get(cid,{}).values():
                x,y=p['point']['x'],p['point']['y']
                if any(d['type'] in {'r','c','l'} and d['bbox'][0]-3<=x<=d['bbox'][2]+3 and d['bbox'][1]-3<=y<=d['bbox'][3]+3 for d in result['components'].values()):
                    p['point']={'x':b[0] if x<(b[0]+b[2])/2 else b[2],'y':round((b[1]+b[3])/2)} if horizontal else {'x':round((b[0]+b[2])/2),'y':b[1] if y<(b[1]+b[3])/2 else b[3]}
    # Distinct devices cannot occupy the same body and share their physical
    # terminal positions. Prefer the candidate with more observed terminals.
    boxes=[(cid,c) for cid,c in result['components'].items() if c['type']=='box']
    boxes.sort(key=lambda item:(len(result['pins'].get(item[0],{})),(item[1]['bbox'][2]-item[1]['bbox'][0])*(item[1]['bbox'][3]-item[1]['bbox'][1])),reverse=True)
    kept=[]
    for cid,c in boxes:
        b=c['bbox'];area=max(1,(b[2]-b[0])*(b[3]-b[1]));ps=[p['point'] for p in result['pins'].get(cid,{}).values()]
        duplicate=False
        for oid,d in kept:
            a=d['bbox'];inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            if inter/area<.7 or len(ps)<2:continue
            qs=[p['point'] for p in result['pins'].get(oid,{}).values()]
            shared=sum(any((p['x']-q['x'])**2+(p['y']-q['y'])**2<=25 for q in qs) for p in ps)
            if shared>=2 and shared/len(ps)>=.8:duplicate=True;break
        if duplicate:
            result['components'].pop(cid);result['pins'].pop(cid,None)
            changes.append({'component':cid,'action':'duplicate overlapping device with shared contacts'})
        else:kept.append((cid,c))
    return result,changes


def build_nets(result, image):
    """Trace green wires, bridging small red junction dots, not component bodies."""
    red,green=masks(image)
    if _ADAPTIVE_ACTIVE and os.environ.get('CV_SNAP_PINS','1')=='1':
        try:snap_pins_to_wires(result,green)
        except Exception:pass
    # Blue labels may be rendered on top of an otherwise straight green wire.
    # Bridge only short collinear gaps with visible blue text and no red symbol.
    rgb=np.asarray(image.convert('RGB')).astype(np.int16)
    blue=(rgb[...,2]>60)&(rgb[...,2]>rgb[...,0]*1.4)&(rgb[...,2]>rgb[...,1]*1.15)
    bridges=np.zeros_like(green)
    for transpose in (False,True):
        gm=green.T if transpose else green;rm=red.T if transpose else red;bm=blue.T if transpose else blue
        target=bridges.T if transpose else bridges
        for y in np.flatnonzero(gm.sum(axis=1)>20):
            spans=[(int(a),int(b)) for a,b in runs(gm[y]) if b-a>=8]
            for (_,end),(start,_) in zip(spans,spans[1:]):
                if 1<=start-end<=5:
                    # A thin red symbol stroke can obscure a straight green
                    # wire. Continue along the wire without joining the red bar.
                    mid=(end+start)//2
                    if rm[max(0,y-8):y+9,max(0,mid-1):mid+2].sum(axis=1).astype(bool).sum()>=7:
                        target[y,end:start]=True
                if not 3<=start-end<=100:continue
                ya,yb=max(0,y-8),min(gm.shape[0],y+9)
                if bm[ya:yb,end:start].sum()<6 or rm[max(0,y-2):y+3,end:start].any():continue
                target[y,end:start]=True
    green=green|bridges
    red_labels,_=ndi.label(red)
    dots=np.zeros_like(red)
    junctions=[]
    near_green=ndi.binary_dilation(green,iterations=2)
    for i,sl in enumerate(ndi.find_objects(red_labels),1):
        if sl is None:continue
        h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
        if 3<=h<=15 and 3<=w<=15 and .5<h/w<2:
            region=red_labels[sl]==i
            if region.mean()>.4 and near_green[sl].any():
                dots[sl]|=region
                junctions.append(((sl[1].start+sl[1].stop-1)//2,(sl[0].start+sl[0].stop-1)//2))
    # Junctions can touch a red pin stem, so their connected component need
    # not be small. A disk opening isolates the filled dot from thin stems.
    yy,xx=np.mgrid[-3:4,-3:4]
    disk=xx*xx+yy*yy<=9
    round_core=ndi.binary_opening(red,structure=disk)
    dot_labels,_=ndi.label(round_core)
    for sl in ndi.find_objects(dot_labels):
        if sl is None:continue
        h,w=sl[0].stop-sl[0].start,sl[1].stop-sl[1].start
        if 5<=h<=21 and 5<=w<=21 and near_green[sl].any():
            dots[sl]|=round_core[sl]
            center=((sl[1].start+sl[1].stop-1)//2,(sl[0].start+sl[0].stop-1)//2)
            if center not in junctions:junctions.append(center)
    # Raster antialiasing leaves a 1-2 pixel neutral rim between red and green.
    wire=green|ndi.binary_dilation(dots,iterations=2)
    # A plain crossing without a red dot connects opposite directions only.
    horizontal=ndi.binary_erosion(green,structure=np.ones((1,11)))
    vertical=ndi.binary_erosion(green,structure=np.ones((11,1)))
    crossmask=ndi.binary_dilation(horizontal,iterations=1) & ndi.binary_dilation(vertical,iterations=1) & ~ndi.binary_dilation(dots,iterations=10)
    crosslabels,_=ndi.label(crossmask)
    crosses=[];cut=wire.copy()
    for sl in ndi.find_objects(crosslabels):
        if sl is None:continue
        x=(sl[1].start+sl[1].stop-1)//2;y=(sl[0].start+sl[0].stop-1)//2
        if 5<=x<wire.shape[1]-5 and 5<=y<wire.shape[0]-5:
            if all(green[yy-1:yy+2,xx-1:xx+2].any() for xx,yy in [(x-5,y),(x+5,y),(x,y-5),(x,y+5)]):
                crosses.append((x,y));cut[y-3:y+4,x-3:x+4]=False
    labels,count=ndi.label(cut,structure=np.ones((3,3)))
    parent=list(range(count+1))
    def root(k):
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    def join(a,b):
        if a and b:parent[root(a)]=root(b)
    links=[]
    for x,y in crosses:
        def nearlabel(xx,yy):
            patch=labels[yy-1:yy+2,xx-1:xx+2];values=patch[patch>0]
            return int(np.bincount(values).argmax()) if len(values) else 0
        left=nearlabel(x-5,y);right=nearlabel(x+5,y)
        up=nearlabel(x,y-5);down=nearlabel(x,y+5)
        join(left,right);join(up,down);links.append((x,y,left,up))
    remap=np.array([root(k) for k in range(count+1)])
    labels=remap[labels]
    links=[(x,y,root(a),root(b)) for x,y,a,b in links]
    groups={}
    # Associate observed pin tips with a nearby colored wire. No cross-body fill.
    for cid,pins in result['pins'].items():
        for pid,p in pins.items():
            x,y=p['point']['x'],p['point']['y'];rad=7
            x0=max(0,x-rad);y0=max(0,y-rad)
            patch=labels[y0:min(labels.shape[0],y+rad+1),x0:min(labels.shape[1],x+rad+1)]
            yy,xx=np.nonzero(patch)
            if not len(xx):continue
            d=(xx+x0-x)**2+(yy+y0-y)**2;k=int(d.argmin())
            if d[k]>rad**2:continue
            label=int(patch[yy[k],xx[k]])
            groups.setdefault(label,[]).append(f'{cid}.{pid[4:]}')
    # Two red pin stems can touch directly without any green wire pixels.
    allpins=[(f'{cid}.{pid[4:]}',cid,p['point']) for cid,ps in result['pins'].items() for pid,p in ps.items()]
    owners={ref:label for label,refs in groups.items() for ref in refs}
    for i,(ref,cid,p) in enumerate(allpins):
        for other,ocid,q in allpins[i+1:]:
            if cid==ocid or (p['x']-q['x'])**2+(p['y']-q['y'])**2>16:continue
            if ref in owners and other in owners:continue
            label=owners.get(ref,owners.get(other,-len(groups)-1))
            for r in (ref,other):
                if r not in owners:groups.setdefault(label,[]).append(r);owners[r]=label
    nets={}
    for label,members in groups.items():
        if not members:continue
        # Extract axis-aligned runs; compress parallel 1-3px raster thickness.
        region=labels==label
        for x,y,hlabel,vlabel in links:
            if label==hlabel:region[y-1:y+2,x-3:x+4]|=wire[y-1:y+2,x-3:x+4]
            if label==vlabel:region[y-3:y+4,x-1:x+2]|=wire[y-3:y+4,x-1:x+2]
        segments=[]
        for orientation in (0,1):
            mask=region if orientation==0 else region.T
            seen=[]
            for y in np.flatnonzero(mask.any(axis=1)):
                for x1,x2 in runs(mask[y]):
                    if x2-x1<8:continue
                    if os.environ.get('CV_CLEAN_SEGMENTS','1')=='1':
                        green_line=green[y,x1:x2] if orientation==0 else green[x1:x2,y]
                        if green_line.sum()<5:continue
                    if any(abs(y-a)<=2 and abs(x1-b)<=3 and abs(x2-c)<=3 for a,b,c in seen):continue
                    seen.append((y,x1,x2))
            for y,x1,x2 in seen:
                cuts=[int(x1),int(x2-1)]
                if os.environ.get('CV_SPLIT_JUNCTIONS','1')=='1':
                    for jx,jy in junctions:
                        along,across=(jx,jy) if orientation==0 else (jy,jx)
                        if abs(across-y)<=2 and x1+3<along<x2-4:cuts.append(int(along))
                cuts=sorted(set(cuts))
                for a,b in zip(cuts,cuts[1:]):
                    pair=[{'x':a,'y':int(y)},{'x':b,'y':int(y)}]
                    if orientation:pair=[{'x':p['y'],'y':p['x']} for p in pair]
                    segments.append(pair)
        cleaned=[];seen_edges=set()
        for pair in segments:
            for p in pair:
                nearby=[j for j in junctions if (j[0]-p['x'])**2+(j[1]-p['y'])**2<=64]
                if nearby:
                    j=min(nearby,key=lambda j:(j[0]-p['x'])**2+(j[1]-p['y'])**2)
                    p.update(x=int(j[0]),y=int(j[1]))
            key=tuple(sorted((p['x'],p['y']) for p in pair))
            if key[0]!=key[1] and key not in seen_edges:
                seen_edges.add(key);cleaned.append(pair)
        # Thick antialiased wires create shorter parallel edge-row runs.
        # Keep the longest supported centerline, not each raster fringe.
        def axis(edge):
            a,b=edge
            return 0 if abs(a['y']-b['y'])<=3 else (1 if abs(a['x']-b['x'])<=3 else -1)
        segments=[]
        for i,e in enumerate(cleaned):
            orient=axis(e)
            length=((e[0]['x']-e[1]['x'])**2+(e[0]['y']-e[1]['y'])**2)**.5
            if any(all((p['x']-jx)**2+(p['y']-jy)**2<=144 for p in e) for jx,jy in junctions):continue
            contained=False
            if orient>=0:
                along,across=('x','y') if orient==0 else ('y','x')
                lo,hi=sorted(p[along] for p in e);center=sum(p[across] for p in e)/2
                for j,other in enumerate(cleaned):
                    if i==j or axis(other)!=orient:continue
                    a,b=sorted(p[along] for p in other);c=sum(p[across] for p in other)/2
                    if abs(c-center)<=3 and a<=lo+3 and b>=hi-3 and b-a>hi-lo+4:
                        contained=True;break
            if not contained:segments.append(e)
        if len(members)==1 and not segments:continue
        nets[f'net_{len(nets)+1}']={'hyperGraph':'('+','.join(dict.fromkeys(members))+')',
            'edges':{f'edge_{i+1}':s for i,s in enumerate(segments)}}
    result['nets']=nets
    return result
