"""Separate overlapping three-bar grounds using their distinct shortest bars."""
import numpy as np
from scipy import ndimage as ndi


def overlapping_grounds(red,contacts):
    found=[]
    for transpose in (False,True):
        mask=red.T if transpose else red
        labels,_=ndi.label(ndi.binary_opening(mask,structure=np.ones((1,6))))
        lines=[]
        for sl in ndi.find_objects(labels):
            if sl is None:continue
            y,x=sl
            if y.stop-y.start<=4 and 6<=x.stop-x.start<=120:
                lines.append((x.start,x.stop-1,(y.start+y.stop-1)//2))
        for i,a in enumerate(lines):
            for b in lines[i+1:]:
                ca,cb=(a[0]+a[1])/2,(b[0]+b[1])/2
                small=a[1]-a[0];spread=abs(ca-cb);center=(ca+cb)/2
                if abs(a[2]-b[2])>2 or abs(small-(b[1]-b[0]))>3 or not 8<=spread<=45:continue
                for sign in (-1,1):
                    mids=[c for c in lines if 4<=(c[2]-a[2])*sign<=12 and abs((c[0]+c[1])/2-center)<=3 and c[1]-c[0]>small+spread+4]
                    for m in mids:
                        bigs=[c for c in lines if 4<=(c[2]-m[2])*sign<=12 and abs((c[0]+c[1])/2-center)<=3 and c[1]-c[0]>m[1]-m[0]+4]
                        for big in bigs:
                            width=big[1]-big[0]-spread
                            if not 16<=width<=70 or not .25*width<small<.65*width:continue
                            for pos in (ca,cb):
                                box=[round(pos-width/2),min(a[2],big[2]),round(pos+width/2),max(a[2],big[2])]
                                point=[round(pos),round(big[2]+sign*width/2)]
                                if transpose:box=[box[1],box[0],box[3],box[2]];point=point[::-1]
                                close=[p for p in contacts if np.linalg.norm(np.array(point)-p)<=6]
                                if close:point=min(close,key=lambda p:np.linalg.norm(np.array(point)-p)).tolist()
                                if not any(sum(abs(x-y) for x,y in zip(box,q[0]))<10 for q in found):found.append((box,point))
    return found
