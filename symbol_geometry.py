"""Pixel-supported symbol geometry, independent of reference annotations."""
import numpy as np
from scipy import ndimage as ndi


def port_shapes(red,green,_close=True):
    closed=ndi.binary_closing(red,structure=np.ones((3,3))) if _close else red
    holes=ndi.binary_fill_holes(closed)&~closed
    labels,_=ndi.label(holes);out=[]
    for sl in ndi.find_objects(labels):
        if sl is None:continue
        ys,xs=sl;h,w=ys.stop-ys.start,xs.stop-xs.start
        if min(w,h)<15 or max(w,h)>120 or not 1.65<max(w,h)/min(w,h)<4.5:continue
        patch=holes[sl];horizontal=w>h
        widths=patch.sum(axis=0 if horizontal else 1)
        if np.median(widths)<.8*max(widths):continue
        n=len(widths);a=widths[max(1,n//8)];b=widths[min(n-2,7*n//8)]
        if min(a,b)>.7*max(widths) or max(a,b)<.85*max(widths):continue
        tip_low=a<b
        bbox=[xs.start-2,ys.start-2,xs.stop+1,ys.stop+1]
        cx,cy=(bbox[0]+bbox[2])//2,(bbox[1]+bbox[3])//2
        choices=[];stems=[]
        for low in (True,False):
            sign=-1 if low else 1
            x,y=((bbox[0] if low else bbox[2]),cy) if horizontal else (cx,(bbox[1] if low else bbox[3]))
            support=0
            for step in range(1,55):
                xx,yy=(x+sign*step,y) if horizontal else (x,y+sign*step)
                if not(2<=xx<red.shape[1]-2 and 2<=yy<red.shape[0]-2):break
                if green[yy-2:yy+3,xx-2:xx+3].any():
                    choices.append((step,low,[xx,yy]));break
                if step>3 and red[yy-1:yy+2,xx-1:xx+2].any():support+=1
                if step>5 and not red[yy-2:yy+3,xx-2:xx+3].any():break
            if support>=5:stems.append((support,low))
        if choices:
            _,connected_low,point=min(choices)
        else:
            connected_low=max(stems)[1] if stems else tip_low
            lead=min(w,h)+2
            point=([bbox[0]-lead if connected_low else bbox[2]+lead,cy] if horizontal else [cx,bbox[1]-lead if connected_low else bbox[3]+lead])
        out.append({'bbox':bbox,'point':point,'type':'net_input' if connected_low==tip_low else 'net_output'})
    if _close:
        for s in port_shapes(red,green,False):
            if not any(sum(abs(a-b) for a,b in zip(s['bbox'],q['bbox']))<15 for q in out):out.append(s)
    return out


def normalize_ports(result,shapes):
    candidates=[]
    for cid,c in list(result['components'].items()):
        if c['type'] not in {'net_input','net_output'}:continue
        result['components'].pop(cid);pins=result['pins'].pop(cid,{})
        b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        close=[s for s in shapes if abs(cx-(s['bbox'][0]+s['bbox'][2])/2)<65 and abs(cy-(s['bbox'][1]+s['bbox'][3])/2)<65]
        if not close:continue  # Text alone is not a port symbol.
        s=min(close,key=lambda s:abs(cx-(s['bbox'][0]+s['bbox'][2])/2)+abs(cy-(s['bbox'][1]+s['bbox'][3])/2))
        value=c.get('value')
        if not value:
            import re
            value=re.sub(r'_\d+$','',cid)
        if any(item[1]['bbox']==s['bbox'] for item in candidates):continue
        candidates.append((value,s))
    counts={}
    for value,s in sorted(candidates,key=lambda item:(item[1]['bbox'][1],item[1]['bbox'][0])):
        counts[value]=counts.get(value,0)+1
        cid=value+('' if counts[value]==1 else '_'+str(counts[value]))
        result['components'][cid]={'Name':cid,'type':s['type'],'value':value,'bbox':s['bbox']}
        result['pins'][cid]={'pin_1':{'pinname':'1','point':dict(zip(('x','y'),s['point']))}}


def extend_led_arrows(result,red):
    leds={cid:c for cid,c in result['components'].items() if c['type']=='led'}
    if not leds:return
    cores={cid:c['bbox'].copy() for cid,c in leds.items()}
    labels,_=ndi.label(red,structure=np.ones((3,3)))
    additions={cid:[] for cid in leds}
    for index,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        ys,xs=sl;h,w=ys.stop-ys.start,xs.stop-xs.start
        if not(7<=h<=30 and 7<=w<=30 and .4<h/w<2.5):continue
        pixels=labels[sl]==index
        if not .12<pixels.mean()<.7:continue
        # Arrow strokes are diagonal; parallel capacitor/ground bars are not.
        yy,xx=np.nonzero(pixels)
        if abs(np.corrcoef(xx,yy)[0,1])<.45:continue
        ax,ay=(xs.start+xs.stop)/2,(ys.start+ys.stop)/2
        choices=[]
        for cid,c in leds.items():
            b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            dx=max(b[0]-ax,0,ax-b[2]);dy=max(b[1]-ay,0,ay-b[3])
            if dx*dx+dy*dy<=40**2:choices.append(((ax-cx)**2+(ay-cy)**2,cid))
        if choices:additions[min(choices)[1]].append([xs.start,ys.start,xs.stop-1,ys.stop-1])
    # Emission arrows may touch a neighboring terminal line. Remove long axis
    # strokes to expose the diagonal fragments, but exclude all diode bodies.
    diagonal=red & ~ndi.binary_opening(red,structure=np.ones((1,9))) & ~ndi.binary_opening(red,structure=np.ones((9,1)))
    for c in leds.values():
        b=list(map(int,c['bbox']));diagonal[max(0,b[1]-2):b[3]+3,max(0,b[0]-2):b[2]+3]=False
    dl,_=ndi.label(diagonal,structure=np.ones((3,3)))
    for idx,sl in enumerate(ndi.find_objects(dl),1):
        if sl is None:continue
        ys,xs=sl;h,w=ys.stop-ys.start,xs.stop-xs.start
        if not(5<=h<=25 and 5<=w<=25):continue
        yy,xx=np.nonzero(dl[sl]==idx)
        if len(xx)<8 or abs(np.corrcoef(xx,yy)[0,1])<.65:continue
        ax,ay=(xs.start+xs.stop)/2,(ys.start+ys.stop)/2;choices=[]
        for cid,c in leds.items():
            b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
            if (ax-cx)**2+(ay-cy)**2<=38**2:choices.append(((ax-cx)**2+(ay-cy)**2,cid))
        if choices:additions[min(choices)[1]].append([xs.start,ys.start,xs.stop-1,ys.stop-1])
    for cid,boxes in additions.items():
        b=leds[cid]['bbox']
        for a in boxes:b[:]=[min(a[0],b[0]),min(a[1],b[1]),max(a[2],b[2]),max(a[3],b[3])]
    # Adjacent equal LED cores can share a connected pixel component with
    # each other's arrows. Transfer only a visually verified arrow mask,
    # never the component label or an unverified geometric template.
    completed={cid:c['bbox'].copy() for cid,c in leds.items()}
    support=ndi.binary_dilation(red,iterations=1)
    for cid,core in cores.items():
        for source,a in cores.items():
            if source==cid or max(abs((core[2]-core[0])-(a[2]-a[0])),abs((core[3]-core[1])-(a[3]-a[1])))>2:continue
            dx=round((core[0]+core[2]-a[0]-a[2])/2);dy=round((core[1]+core[3]-a[1]-a[3])/2)
            if not 15<=dx*dx+dy*dy<=100**2:continue
            b=completed[source];x0,y0,x1,y1=map(int,b)
            yy,xx=np.nonzero(red[max(0,y0):y1+1,max(0,x0):x1+1]);xx+=max(0,x0);yy+=max(0,y0)
            # Use the dominant protruding side only: other sides may contain
            # terminal leads or an adjacent diode's core.
            side=int(np.argmax([a[0]-x0,a[1]-y0,x1-a[2],y1-a[3]]))
            outside=[xx<a[0]-2,yy<a[1]-2,xx>a[2]+2,yy>a[3]+2][side]
            xx,yy=xx[outside],yy[outside]
            if len(xx)<25:continue
            tx,ty=xx+dx,yy+dy
            if np.any(tx<0) or np.any(tx>=red.shape[1]) or np.any(ty<0) or np.any(ty>=red.shape[0]):continue
            if support[ty,tx].mean()<.85:continue
            old=leds[cid]['bbox'];old[:]=[min(old[0],x0+dx),min(old[1],y0+dy),max(old[2],x1+dx),max(old[3],y1+dy)]


def diode_boxes(red):
    closed=ndi.binary_closing(red,structure=np.ones((3,3)))
    holes=ndi.binary_fill_holes(closed)&~closed
    labels,_=ndi.label(holes);boxes=[]
    for index,sl in enumerate(ndi.find_objects(labels),1):
        if sl is None:continue
        ys,xs=sl;h,w=ys.stop-ys.start,xs.stop-xs.start
        if 9<=w<=40 and 9<=h<=40 and .65<w/h<1.6:
            fill=(labels[sl]==index).mean()
            if .3<fill<.8:boxes.append([xs.start-3,ys.start-3,xs.stop+2,ys.stop+2])
    return boxes


def refine_diodes(result,red,contacts):
    cores=diode_boxes(red);used=set()
    for cid,c in result['components'].items():
        if c['type'] not in {'led','d'}:continue
        b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        candidates=[]
        for i,a in enumerate(cores):
            x,y=(a[0]+a[2])/2,(a[1]+a[3])/2
            if i not in used and b[0]-10<=x<=b[2]+10 and b[1]-10<=y<=b[3]+10:
                candidates.append(((x-cx)**2+(y-cy)**2,i))
        if not candidates:continue
        _,i=min(candidates);a=cores[i];used.add(i)
        x,y=round((a[0]+a[2])/2),round((a[1]+a[3])/2)
        def support(horizontal):
            total=0
            for sign in (-1,1):
                edge=(a[0] if sign<0 else a[2]) if horizontal else (a[1] if sign<0 else a[3])
                for step in range(4,12):
                    xx,yy=(edge+sign*step,y) if horizontal else (x,edge+sign*step)
                    if 1<=xx<red.shape[1]-1 and 1<=yy<red.shape[0]-1:total+=int(red[yy-1:yy+2,xx-1:xx+2].any())
            return total
        horizontal=support(True)>support(False);pins={}
        for num,sign in enumerate((-1,1),1):
            edge=(a[0] if sign<0 else a[2]) if horizontal else (a[1] if sign<0 else a[3])
            choices=[]
            for px,py in contacts:
                cross=py-y if horizontal else px-x;distance=((px if horizontal else py)-edge)*sign
                if abs(cross)<=4 and 0<distance<85:choices.append((distance,[int(px),int(py)]))
            if choices:
                point=min(choices)[1];pins['pin_'+str(num)]={'pinname':str(num),'point':dict(zip(('x','y'),point))}
        if len(pins)==2:
            result['pins'][cid]=pins;c['bbox']=a.copy()
