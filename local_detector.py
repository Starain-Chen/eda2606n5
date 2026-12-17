"""Standalone ONNX CPU symbol proposals. No torch, ultralytics, or API dependency."""
import json
from pathlib import Path
import numpy as np
from PIL import Image

COMPETITION_TYPES={'Box':'box','R':'r','C':'c','L':'l','D':'d','LED':'led','Gnd':'gnd',
                   'V':'v','PIN':'pin','Switch':'switch','MOSFET':'mosfet','BJT':'bjt',
                   'NET_input':'net_input','Net_output':'net_output'}

def iou(a,b):
    area=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    union=(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-area
    return area/union if union>0 else 0.

def nms(boxes,threshold=.45,class_aware=False):
    kept=[]
    for box in sorted(boxes,key=lambda x:x['confidence'],reverse=True):
        if not any((not class_aware or box['category']==b['category']) and iou(box['bbox'],b['bbox'])>threshold for b in kept):
            kept.append(box)
    return kept

def starts(length,tile=960,overlap=160):
    return [0] if length<=tile else sorted(set(list(range(0,length-tile+1,tile-overlap))+[length-tile]))

def letterbox(image,size=640):
    w,h=image.size;scale=min(size/w,size/h)
    nw,nh=round(w*scale),round(h*scale)
    left,top=round((size-nw)/2-.1),round((size-nh)/2-.1)
    canvas=Image.new('RGB',(size,size),(114,114,114))
    canvas.paste(image.resize((nw,nh),Image.Resampling.BILINEAR),(left,top))
    tensor=np.asarray(canvas,dtype=np.float32).transpose(2,0,1)[None]/255.
    return np.ascontiguousarray(tensor),scale,left,top

class LocalDetector:
    def __init__(self,weights,device=None):
        import onnxruntime as ort
        weights=Path(weights)
        self.names=json.loads(weights.with_name('classes.json').read_text(encoding='utf-8'))
        options=ort.SessionOptions();options.intra_op_num_threads=2;options.inter_op_num_threads=1
        self.session=ort.InferenceSession(str(weights),sess_options=options,providers=['CPUExecutionProvider'])
        self.input_name=self.session.get_inputs()[0].name

    def _crop(self,image,confidence):
        tensor,scale,left,top=letterbox(image)
        raw=self.session.run(None,{self.input_name:tensor})[0]
        if raw.ndim!=3 or raw.shape[1]!=4+len(self.names):raise ValueError('Unexpected detector output schema')
        rows=raw[0].T;classes=rows[:,4:].argmax(axis=1);scores=rows[np.arange(len(rows)),4+classes]
        result=[];w,h=image.size
        for row,cls,score in zip(rows[scores>=confidence],classes[scores>=confidence],scores[scores>=confidence]):
            if not np.isfinite(row).all():continue
            cx,cy,bw,bh=map(float,row[:4])
            box=[max(0.,(cx-bw/2-left)/scale),max(0.,(cy-bh/2-top)/scale),
                 min(float(w),(cx+bw/2-left)/scale),min(float(h),(cy+bh/2-top)/scale)]
            if box[2]<=box[0] or box[3]<=box[1]:continue
            category=self.names[str(int(cls))]
            result.append({'category':category,'competition_type':COMPETITION_TYPES.get(category),
                           'confidence':float(score),'bbox':box})
        return nms(result,.7,class_aware=True)

    def predict(self,path,confidence=.5):
        with Image.open(path) as image:im=image.convert('RGB')
        w,h=im.size;windows=[(0,0,w,h)]
        if max(w,h)>960:
            windows += [(x,y,min(x+960,w),min(y+960,h)) for y in starts(h) for x in starts(w)]
        out=[]
        for x1,y1,x2,y2 in windows:
            for item in self._crop(im.crop((x1,y1,x2,y2)),confidence):
                box=item['bbox']
                if (x1 and box[0]<3) or (y1 and box[1]<3) or (x2<w and box[2]>x2-x1-3) or (y2<h and box[3]>y2-y1-3):continue
                item['bbox']=[box[0]+x1,box[1]+y1,box[2]+x1,box[3]+y1];out.append(item)
        return nms(out)
