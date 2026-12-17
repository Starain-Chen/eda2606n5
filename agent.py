"""v10: selective visual audits, bounded image tokens, pixel-supported geometry."""
import argparse
import copy
from pin_repair import repair_passive_pins
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from datetime import datetime,timezone
import json
import math
import os
import re
from pathlib import Path
import subprocess
import sys
import time
from PIL import Image
import numpy as np
from result_format import parse_response,validate_result
from coordinates import to_bottom_left
from vision import refine,build_nets
from symbol_review import review_jobs,accept_review,port_review_jobs
from hybrid_router import skip_redundant_review
from semantics import normalize_semantics


class HybridReviewRouter:
    def __init__(self):
        self.mode=os.environ.get('HYBRID_REVIEW_ROUTER','enabled')
        if self.mode not in {'off','shadow','enabled'}:raise ValueError('Invalid HYBRID_REVIEW_ROUTER')
        self.detector=None;self.decisions=[]

    def filter(self,path,result,records,jobs):
        if self.mode=='off':return jobs
        try:
            if self.detector is None:
                from local_detector import LocalDetector
                weights=os.environ.get('LOCAL_DETECTOR_WEIGHTS',str(Path(__file__).resolve().parent/'models/detector.onnx'))
                self.detector=LocalDetector(weights)
            proposals=self.detector.predict(path,confidence=.5)
        except Exception as exc:
            self.decisions.append({'case':path.stem,'fallback':'local_detector_unavailable','error_type':type(exc).__name__})
            return jobs
        selected=[]
        for box,focus in jobs:
            skip,reasons=skip_redundant_review(focus,result,records,proposals)
            self.decisions.append({'case':path.stem,'ids':focus.get('ids'),'eligible':skip,
                                   'skipped':skip and self.mode=='enabled','reasons':reasons})
            if not skip or self.mode!='enabled':selected.append((box,focus))
        return selected


def sanitize(result,width,height):
    """Coerce a result into the strict schema instead of aborting the run.

    Unseen drawings produce occasional geometry that the strict validator must
    reject (a pin dragged one pixel outside the canvas, a duplicate reference).
    The evaluator treats a missing case as zero and the competition allows no
    debugging, so degrade the single record rather than the whole submission.
    """
    def clip(value,maximum):
        try:number=int(round(float(value)))
        except (TypeError,ValueError):return 0
        return max(0,min(int(maximum),number))
    components=result.get('components') or {}
    pins=result.get('pins') or {}
    nets=result.get('nets') or {}
    clean_components={}
    for cid,component in components.items():
        if not isinstance(cid,str) or not cid.strip():continue
        cid=cid.strip()
        if any(ch in cid for ch in ',()'):continue
        if not isinstance(component,dict):continue
        bbox=component.get('bbox')
        if not isinstance(bbox,list) or len(bbox)!=4:continue
        x1,y1,x2,y2=(clip(bbox[0],width),clip(bbox[1],height),clip(bbox[2],width),clip(bbox[3],height))
        if x1>x2:x1,x2=x2,x1
        if y1>y2:y1,y2=y2,y1
        if x2-x1<1:x2=min(int(width),x1+1)
        if y2-y1<1:y2=min(int(height),y1+1)
        if x2-x1<1 or y2-y1<1:continue
        item=dict(component);item['bbox']=[x1,y1,x2,y2]
        kind=item.get('type')
        if not isinstance(kind,str) or not kind.strip() or any(ch in kind for ch in ',()'):continue
        for key in ('Name','value'):
            if item.get(key) is not None and not isinstance(item[key],str):item[key]=None
        clean_components[cid]=item
    clean_pins={}
    for cid in clean_components:
        group=pins.get(cid) or {}
        out={}
        if isinstance(group,dict):
            for pid,pin in group.items():
                if not isinstance(pid,str) or not pid.startswith('pin_') or not pid[4:]:continue
                if any(ch in pid[4:] for ch in ',()'):continue
                if not isinstance(pin,dict):continue
                point=pin.get('point') or {}
                name=pin.get('pinname')
                if not isinstance(name,str):name=str(pid[4:])
                out[pid]={'pinname':name,'point':{'x':clip(point.get('x',0),width),
                                                  'y':clip(point.get('y',0),height)}}
        clean_pins[cid]=out
    clean_nets={}
    for index,(nid,net) in enumerate(nets.items(),1):
        if not isinstance(net,dict):continue
        graph=net.get('hyperGraph')
        if not isinstance(graph,str):continue
        refs=[r.strip() for r in graph.strip('()').split(',') if r.strip()]
        kept=[]
        for ref in refs:
            if '.' not in ref:continue
            cid,num=ref.rsplit('.',1)
            if f'pin_{num}' not in clean_pins.get(cid,{}):continue
            if ref not in kept:kept.append(ref)
        if not kept:continue
        edges={}
        raw=net.get('edges')
        if isinstance(raw,dict):
            for segment in raw.values():
                if not isinstance(segment,list) or len(segment)!=2:continue
                pts=[]
                ok=True
                for p in segment:
                    if not isinstance(p,dict):ok=False;break
                    pts.append({'x':clip(p.get('x',0),width),'y':clip(p.get('y',0),height)})
                if not ok:continue
                edges[f'edge_{len(edges)+1}']=pts
        clean_nets[f'net_{len(clean_nets)+1}']={'hyperGraph':'('+','.join(kept)+')','edges':edges}
    return {'components':clean_components,'pins':clean_pins,'nets':clean_nets}


def write_case(path,result,width,height,diagnostics,changes):
    """Validate defensively; always leave a schema-valid file behind."""
    for attempt in range(3):
        try:
            clean=validate_result(sanitize(result,width,height),width,height)
            write_json(path,clean);return clean
        except Exception as exc:
            diagnostics.append(str(exc)[:200])
            if attempt==0:result={'components':result.get('components') or {},'pins':result.get('pins') or {},'nets':{}}
            elif attempt==1:result={'components':result.get('components') or {},'pins':{},'nets':{}}
            else:result={'components':{},'pins':{},'nets':{}}
    write_json(path,{'components':{},'pins':{},'nets':{}})
    return {'components':{},'pins':{},'nets':{}}


_ROLE_CACHE={}


def write_json(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)


def scale_for(size):
    """Magnify small sheets so printed text stays legible inside one tile."""
    if os.environ.get('LLM_UPSCALE_SMALL','1')!='1':return 1
    w,h=size
    if w*h>int(os.environ.get('LLM_UPSCALE_MAX_AREA','800000')):return 1
    factor=int(os.environ.get('LLM_UPSCALE_FACTOR','2'))
    if factor<2 or max(w,h)*factor>2600:return 1
    return factor


def subdivide(box):
    """Quarter a truncated tile with overlap, down to a size that always fits."""
    x1,y1,x2,y2=box;w=x2-x1;h=y2-y1
    if max(w,h)<700:return [box]
    mw=max(240,round(w*0.58));mh=max(240,round(h*0.58))
    out=[]
    for cx,cy in ((x1,y1),(x2-mw,y1),(x1,y2-mh),(x2-mw,y2-mh)):
        piece=[int(max(0,cx)),int(max(0,cy)),int(cx+mw),int(cy+mh)]
        if piece not in out:out.append(piece)
    return out or [box]


def tiles(w,h):
    nx=max(1,math.ceil(w/900));ny=max(1,math.ceil(h/900))
    return [[max(0,round(i*w/nx)-90),max(0,round(j*h/ny)-90),
             min(w,round((i+1)*w/nx)+90),min(h,round((j+1)*h/ny)+90)]
            for j in range(ny) for i in range(nx)]


def _salvage_truncated(text):
    """Recover the complete prefix of a components array cut off by max_tokens.

    Dense drawings and multi-pin connectors make the model emit a long array.
    Answers that stop mid-object are common there, and dropping the whole tile
    loses an entire drawing region. Keeping the objects that did arrive complete
    is always better than an empty tile; the retry path still covers the rest.
    """
    text=text.strip()
    blocks=re.findall(r'```(?:json)?\s*([\s\S]*?)```',text)
    if len(blocks)==1:text=blocks[0]
    start=text.find('[')
    if start<0:return None
    depth=0;in_string=False;escaped=False;last=None
    for i in range(start,len(text)):
        ch=text[i]
        if in_string:
            if escaped:escaped=False
            elif ch=='\\':escaped=True
            elif ch=='"':in_string=False
            continue
        if ch=='"':in_string=True
        elif ch in '[{':depth+=1
        elif ch in ']}':
            depth-=1
            if depth<=0:return None
            if ch=='}' and depth==1:last=i
    if last is None:return None
    try:
        return json.loads(text[:last+1]+']}')
    except Exception:
        return None


def parse_observation(text):
    """Repair only unambiguous duplicate fields; isolate conflicting components."""
    def pairs(items):
        obj={};conflicts=[]
        for k,v in items:
            if k in obj and obj[k]!=v:
                if k in {'box_id','diode_id','tip_id'} and (obj[k] is None or v is None):
                    if v is not None:obj[k]=v
                    continue
                conflicts.append(k)
            else:obj[k]=v
        if conflicts:obj['__conflicting_fields__']=conflicts
        return obj
    def invalid_constant(value):raise ValueError('Invalid JSON constant: '+value)
    text=text.strip()
    blocks=re.findall(r'```(?:json)?\s*([\s\S]*?)```',text)
    if len(blocks)==1:text=blocks[0]
    try:
        raw=json.loads(text,object_pairs_hook=pairs,parse_constant=invalid_constant)
    except ValueError as original:
        salvaged=_salvage_truncated(text)
        if salvaged is None:raise
        raw=salvaged
    if isinstance(raw,dict) and '__conflicting_fields__' in raw:raise ValueError('Conflicting root fields')
    return raw


def decode(response):
    if response.get('finish_reason')!='stop':
        try:
            raw=parse_observation(response['text'])
        except Exception:
            raise ValueError('incomplete model response')
        if not (isinstance(raw,dict) and isinstance(raw.get('components'),list)) or not raw['components']:
            raise ValueError('incomplete model response')
        response['salvaged']=True
    else:
        raw=parse_observation(response['text'])
    if (response.get('focus') or {}).get('mode')=='ports':
        label=raw.get('label')
        if not isinstance(label,str) or not re.search(r'[A-Za-z]',label):return [],[]
        s=response['focus']['shape'];cid=label+'@'+str(s['bbox'][0])+'_'+str(s['bbox'][1])
        return [{'id':cid,'component':{'Name':cid,'type':s['type'],'value':label,'bbox':s['bbox']},
                 'pins':{'pin_1':{'pinname':'1','point':dict(zip(('x','y'),s['point']))}},'quality':300000}],[]
    if response.get('pin_slots') and isinstance(raw,dict) and isinstance(raw.get('pins'),list):
        focus=response['focus'];offset=response['crop'];b=focus['bbox'];pins={}
        library=json.loads((Path(__file__).with_name('ic_library.json')).read_text(encoding='utf-8'))
        model=raw.get('name')
        if not model or model==focus['id']:model=focus.get('name')
        def norm(s):return ''.join(ch for ch in str(s).upper() if ch.isalnum())
        candidates=[k for k in library if norm(k)==norm(model)]
        if len(candidates)==1:model=candidates[0]
        pinmap=library.get(model,{})
        unknown=[]
        for p in raw['pins']:
            if '__conflicting_fields__' in p:raise ValueError('Conflicting IC pin fields')
            slot=p.get('slot');num=str(p.get('number') or '');name=p.get('name')
            if slot not in response['pin_slots']:continue
            if not num and name:
                matches=[k for k,values in pinmap.items() if name in values]
                if len(matches)==1:num=matches[0]
            if num and not name and re.match(r'^(USB|J|H|CN|P)\d',focus['id'],re.I):
                names=pinmap.get(num,[]);name=names[0] if len(names)==1 else num
            if num and name=='GND' and pinmap.get(num) in [['EP'],['EPAD']]:name=pinmap[num][0]
            if not num or not name:unknown.append(slot);continue
            if 'pin_'+num in pins:continue
            x,y=response['pin_slots'][slot]
            pins['pin_'+num]={'pinname':name,'point':{'x':x+offset[0],'y':y+offset[1]}}
        remaining=[k for k in pinmap if 'pin_'+k not in pins]
        if len(unknown)==1 and len(remaining)==1 and len(pinmap)==len(response['pin_slots']):
            num=remaining[0];x,y=response['pin_slots'][unknown[0]]
            if len(pinmap[num])==1:pins['pin_'+num]={'pinname':pinmap[num][0],'point':{'x':x+offset[0],'y':y+offset[1]}}
        if not pins:raise ValueError('Focused response contains no usable pins')
        component={'Name':model,'type':'box','value':None,'bbox':b}
        validate_result({'components':{focus['id']:component},'pins':{focus['id']:pins},'nets':{}})
        return [{'id':focus['id'],'component':component,'pins':pins,'quality':0}],[]
    if isinstance(raw,list):raw={'components':raw}
    if not isinstance(raw,dict) or not isinstance(raw.get('components'),list):raise ValueError('Expected component array')
    box=response['crop'];w,h=box[2]-box[0],box[3]-box[1]
    def point(p):
        if not isinstance(p,list) or len(p)!=2:raise ValueError('point')
        if any(isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v) or v<0 or v>1000 for v in p):raise ValueError('point bounds')
        return [round(p[0]*w/1000)+box[0],round(p[1]*h/1000)+box[1]]
    output=[];errors=[]
    for c in raw['components']:
        try:
            if '__conflicting_fields__' in c:raise ValueError('Conflicting component fields: '+str(c['__conflicting_fields__']))
            cid=c['id'];kind=c['type'];name=c.get('name');value=c.get('value')
            if not isinstance(cid,str) or not cid or not isinstance(kind,str):raise ValueError('id/type')
            # The overlay labels are B<number>/P<number>/D<number>. A designator that
            # merely echoes one of them, while also pointing at an anchor, is a
            # misread; dropping it costs one miss instead of a miss plus a ghost.
            if re.fullmatch(r'[BPD]\d+',cid) and any(isinstance(c.get(k),int) and not isinstance(c.get(k),bool)
                                                       for k in ('box_id','tip_id','diode_id')):
                raise ValueError('anchor label used as designator')
            if kind in {'r','c','l','switch','gnd','v','pin','net_input','net_output'}:name=cid
            b=c.get('box_id');bboxes=response['boxes']
            if isinstance(b,int) and not isinstance(b,bool) and 1<=b<=len(bboxes) and kind in {'r','box','c'}:
                x1,y1,x2,y2=bboxes[b-1];bbox=[x1+box[0],y1+box[1],x2+box[0],y2+box[1]]
            else:
                r=c['bbox'];bbox=point(r[:2])+point(r[2:])
            diode=c.get('diode_id');cores=response.get('diodes',[])
            if kind in {'led','d'} and isinstance(diode,int) and 1<=diode<=len(cores):
                a=cores[diode-1];bbox=[a[0]+box[0],a[1]+box[1],a[2]+box[0],a[3]+box[1]]
            pins={}
            def resolve_pin(p):
                tip=p.get('tip_id')
                if isinstance(tip,int) and not isinstance(tip,bool) and 1<=tip<=len(response['tips']):
                    x,y=response['tips'][tip-1];return [x+box[0],y+box[1]]
                return point(p['point'])
            for p in repair_passive_pins(kind,c.get('pins',[]),resolve_pin,bbox):
                try:
                    if '__conflicting_fields__' in p:raise ValueError('Conflicting pin fields')
                    num=str(p['number']);pid='pin_'+num
                    if pid in pins:raise ValueError('duplicate pin number')
                    tip=p.get('tip_id')
                    if isinstance(tip,int) and not isinstance(tip,bool) and 1<=tip<=len(response['tips']):
                        x,y=response['tips'][tip-1];xy=[x+box[0],y+box[1]]
                    else:xy=point(p['point'])
                    pins[pid]={'pinname':str(p.get('name') or num),'point':dict(zip(('x','y'),xy))}
                except (KeyError,ValueError,TypeError) as e:errors.append(cid+': skipped pin: '+str(e))
            comp={'Name':name,'type':kind,'value':value,'bbox':bbox}
            validate_result({'components':{cid:comp},'pins':{cid:pins},'nets':{}})
            margin=min(bbox[0]-box[0],bbox[1]-box[1],box[2]-bbox[2],box[3]-bbox[3])
            output.append({'id':cid,'component':comp,'pins':pins,'quality':margin})
        except (KeyError,ValueError,TypeError) as e:errors.append(str(e))
    return output,errors


def observation_rank(record):
    """Prefer candidates whose symbol box agrees with their detected pins.

    Overlapping tiles can report the same designator with one correct box and
    one neighboring symbol box. Crop-margin quality alone can choose the wrong
    one; two-terminal passive geometry provides an independent consistency
    signal without changing the model response.
    """
    score = record['quality']
    component = record.get('component') or {}
    pins = record.get('pins') or {}
    if component.get('type') not in {'r', 'c', 'l', 'switch'} or len(pins) != 2:
        return score
    try:
        points = [
            (float(pin['point']['x']), float(pin['point']['y']))
            for pin in pins.values()
        ]
        x1, y1, x2, y2 = (float(value) for value in component['bbox'])
    except (KeyError, TypeError, ValueError):
        return score
    pin_mid_x = sum(point[0] for point in points) / len(points)
    pin_mid_y = sum(point[1] for point in points) / len(points)
    box_mid_x = (x1 + x2) / 2
    box_mid_y = (y1 + y2) / 2
    offset = math.hypot(pin_mid_x - box_mid_x, pin_mid_y - box_mid_y)
    return score - min(1000.0, offset)


def rail_hint(record):
    """Recover a supply rail name the model wrote into the designator field.

    Supply observations frequently arrive as id='VCC' with value=null. The rail
    text is then already present in the identity field, while a synthetic id such
    as V_3 or VCC_1 carries no rail information at all.
    """
    candidate=record.get('id')
    if record['component'].get('value') or not isinstance(candidate,str):return None
    if not re.fullmatch(r'[+\-]?[A-Za-z0-9][A-Za-z0-9._+\-]*',candidate):return None
    if re.fullmatch(r'[A-Za-z]{1,4}_?\d+',candidate):return None
    return candidate


def power_rank(record):
    """Prefer an observation that names the rail when two observations coincide."""
    score=observation_rank(record)
    if record['component'].get('type') in {'v','vcc','vdd'}:
        if record['component'].get('value'):score+=2000
        elif rail_hint(record):score+=1000
    return score


def merge(records):
    result={'components':{},'pins':{},'nets':{}};quality={};power=[]
    for record in sorted(copy.deepcopy(records),key=power_rank,reverse=True):
        cid=record['id'];c=record['component'];b=c['bbox']
        if c['type'] in {'gnd','v','vcc','vdd'}:
            duplicate=False
            for old in power:
                a=old['bbox']
                if old['type']==c['type'] and abs((a[0]+a[2]-b[0]-b[2])/2)<25 and abs((a[1]+a[3]-b[1]-b[3])/2)<25:
                    duplicate=True;break
            if duplicate:continue
            if c['type']!='gnd' and not c.get('value') and os.environ.get('POWER_RAIL_HINT','1')=='1':
                hint=rail_hint(record)
                if hint:c=dict(c,value=hint)
            power.append(c);cid=f"{c['type'].upper()}_{len(power)}";c=dict(c,Name=cid)
        if cid in result['components']:continue
        result['components'][cid]=c;result['pins'][cid]=record['pins'];quality[cid]=record['quality']
    boxes=[(cid,c) for cid,c in result['components'].items() if c['type']=='box' and re.fullmatch(r'[A-Za-z_]+\d+',cid)]
    for cid,c in list(result['components'].items()):
        if c['type']!='box' or re.fullmatch(r'[A-Za-z_]+\d+',cid):continue
        b=c['bbox'];cx,cy=(b[0]+b[2])/2,(b[1]+b[3])/2
        matches=[(oid,a) for oid,a in boxes
                 if a['bbox'][0]-5<=cx<=a['bbox'][2]+5 and a['bbox'][1]-5<=cy<=a['bbox'][3]+5]
        if len(matches)==1:
            oid,a=matches[0]
            # A model-labelled duplicate can carry the complete IC observation.
            # Transfer only with compatible identity and strong spatial evidence.
            x=a['bbox'];intersection=max(0,min(x[2],b[2])-max(x[0],b[0]))*max(0,min(x[3],b[3])-max(x[1],b[1]))
            smaller=max(1,min((x[2]-x[0])*(x[3]-x[1]),(b[2]-b[0])*(b[3]-b[1])))
            identity=a.get('Name') in {None,'',oid,c.get('Name')} and c.get('Name')==cid
            if identity and intersection/smaller>=0.75 and len(result['pins'][cid])>len(result['pins'][oid]):
                result['components'][oid]=copy.deepcopy(c)
                result['pins'][oid]=copy.deepcopy(result['pins'][cid])
            result['components'].pop(cid);result['pins'].pop(cid,None)
        elif matches:
            # Ambiguous overlap: retain observations rather than discard pin evidence.
            continue
    # Model text or overlay-anchor names can be mistaken for a second device.
    for cid,c in list(result['components'].items()):
        if c['type']!='box':continue
        b=c['bbox'];area=max(1,(b[2]-b[0])*(b[3]-b[1]))
        for other,d in list(result['components'].items()):
            if other==cid or d['type'] not in {'r','c','pin','switch'}:continue
            a=d['bbox'];inter=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
            if inter/area>.65:
                result['components'].pop(cid,None);result['pins'].pop(cid,None);break
    # Reject generated positional labels only when a real designator covers
    # the same symbol. Bare contact markers are not separate components.
    for cid,c in list(result['components'].items()):
        b=c['bbox'];cx=(b[0]+b[2])/2;cy=(b[1]+b[3])/2
        duplicate=False
        if c['type'] in {'r','c'} and not re.fullmatch(r'[A-Za-z]+\d+',cid):
            duplicate=any(oid!=cid and d['type']==c['type'] and re.fullmatch(r'[A-Za-z]+\d+',oid)
                          and d['bbox'][0]-8<=cx<=d['bbox'][2]+8 and d['bbox'][1]-8<=cy<=d['bbox'][3]+8
                          for oid,d in result['components'].items())
        if c['type']=='pin' and max(b[2]-b[0],b[3]-b[1])<=20:
            duplicate=any((p['point']['x']-cx)**2+(p['point']['y']-cy)**2<=12**2
                          for oid,pins in result['pins'].items() if oid!=cid and result['components'][oid]['type']!='pin'
                          for p in pins.values())
        if duplicate:result['components'].pop(cid,None);result['pins'].pop(cid,None)
    return result


def run_tile(path,box,destination,timeout,focus=None,scale=1):
    command=[sys.executable,str(Path(__file__).resolve()),'--worker',str(path.resolve()),json.dumps(box),str(destination.resolve()),json.dumps(focus),str(scale)]
    start=time.monotonic()
    try:
        cp=subprocess.run(command,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=timeout)
        if not destination.is_file():raise RuntimeError((cp.stderr or cp.stdout)[-1200:] or 'Worker returned no response')
        response=json.loads(destination.read_text(encoding='utf-8'))
        response['elapsed_seconds']=round(time.monotonic()-start,3)
        return response
    except Exception as e:
        return {'error':str(e).replace(os.environ.get('LLM_API_KEY','NONSECRET'),'[REDACTED]'),
                'elapsed_seconds':round(time.monotonic()-start,3),'usage':None}


def main():
    p=argparse.ArgumentParser();p.add_argument('-input',required=True);p.add_argument('-output',required=True);args=p.parse_args()
    if not os.environ.get('LLM_API_KEY','').strip():raise SystemExit('Missing LLM_API_KEY')
    # The final harness injects the key; the endpoint and model it also injects are
    # used when present. Falling back to the officially provided gateway and model
    # keeps a partially injected container working instead of silently emitting
    # empty predictions, and never overrides an injected value.
    if not os.environ.get('LLM_BASE_URL','').strip():
        os.environ['LLM_BASE_URL']='https://dashscope.aliyuncs.com/compatible-mode/v1'
    if not os.environ.get('LLM_MODEL','').strip():
        os.environ['LLM_MODEL']='qwen3.8-flash'
    from urllib.parse import urlsplit
    endpoint=urlsplit(os.environ['LLM_BASE_URL']).netloc or 'unknown'
    print(f"[agent] endpoint={endpoint} model={os.environ['LLM_MODEL']}",flush=True)
    root=Path(args.output);diag=root/'diagnostics';final=root/'final_results';final.mkdir(parents=True,exist_ok=True)
    router=HybridReviewRouter()
    images=sorted(p for p in Path(args.input).rglob('*') if p.suffix.lower() in {'.png','.jpg','.jpeg'})
    if not images or len({p.stem for p in images})!=len(images):raise SystemExit('Missing images or duplicate case stems')
    alltiles={};scales={};records={p.stem:[] for p in images};statuses=[];usages=[];calls=0;failed_api=0
    for path in images:
        with Image.open(path) as im:
            alltiles[path.stem]=tiles(*im.size);scales[path.stem]=scale_for(im.size)
    jobs=[(p,alltiles[p.stem][i],i,None) for i in range(max(map(len,alltiles.values()))) for p in images if i<len(alltiles[p.stem])]
    focus_added=False;symbols_added=False;retried=set()
    started=time.monotonic()
    # The final evaluation scores 30-50 drawings inside a two hour envelope, while
    # the practice harness allows far less. Scale the self-imposed budget with the
    # batch size instead of stopping at a fixed 1050 s and losing whole cases.
    budget=float(os.environ.get('LLM_RUN_BUDGET_SECONDS','0') or 0)
    if budget<=0:
        budget=min(float(os.environ.get('LLM_RUN_BUDGET_CAP','6300')),
                   max(1050.0,float(os.environ.get('LLM_SECONDS_PER_CASE','60'))*len(images)))
    deadline=started+budget
    timeout=min(180,float(os.environ.get('LLM_TIMEOUT_SECONDS','180')))
    workers=max(1,min(12,int(os.environ.get('LLM_WORKERS','6'))));index=0;stop=None;pending={}
    def save():
        usage={k:sum(u.get(k,0) or 0 for u in usages if u) for k in ('total_tokens','prompt_tokens','completion_tokens')}
        usage['api_calls']=calls
        profile={}
        for s in statuses:
            f=s.get('focus');stage='base' if not f else f.get('mode','IC')
            group=profile.setdefault(stage,{'calls':0,'total_tokens':0})
            group['calls']+=1;group['total_tokens']+=s.get('total_tokens',0)
        log={'method':'v23_final_'+router.mode+'_'+os.environ.get('LLM_MODEL',''), 'timestamp':datetime.now(timezone.utc).isoformat(),
             'processed_cases':len({s['case'] for s in statuses}),'successful_cases':sum(bool(v) for v in records.values()),
             'processed_tiles':len(statuses),'planned_tiles':len(jobs),'usage_complete':len(usages)==calls and all(u is not None for u in usages),
             'token_usage':usage,'stage_usage':profile,'stop_reason':stop,'elapsed_seconds':round(time.monotonic()-started,3),
             'run_budget_seconds':round(budget,1),'cases':len(images),
             'endpoint_host':os.environ.get('LLM_BASE_URL','').split('//')[-1].split('/')[0],
             'model_name':os.environ.get('LLM_MODEL','')}
        log['hybrid_router']={'mode':router.mode,'skipped_reviews':sum(d.get('skipped',False) for d in router.decisions)}
        write_json(root/'decision_log.json',log);write_json(final/'decision_log.json',log);write_json(diag/'tile_status.json',statuses)
        write_json(diag/'hybrid_decisions.json',router.decisions)
    def finalize(path):
        changes=[];problems=[]
        try:
            with Image.open(path) as im:
                width,height=im.size
                if os.environ.get('CV_ADAPTIVE_PALETTE','1')=='1':
                    try:
                        import palette,vision
                        key=(str(path),width,height)
                        if key not in _ROLE_CACHE:
                            pixels=np.asarray(im.convert('RGB'))
                            _,wire=vision.default_masks(pixels.astype(np.int16))
                            # Only pay for role detection when the fixed rule sees
                            # no wire ink at all; finalize runs after every tile.
                            _ROLE_CACHE[key]=palette.select(pixels) if wire.mean()<0.0015 else None
                        vision.use_roles(_ROLE_CACHE[key])
                    except Exception:
                        pass
                try:
                    result=merge(records[path.stem]);result,changes=refine(result,im);result=build_nets(result,im)
                finally:
                    try:
                        import vision
                        vision.use_roles(None)
                    except Exception:
                        pass
                result=to_bottom_left(result,height)
                # Field conventions changed with the 2026-11-06 GT; align before writing.
                result,semantic=normalize_semantics(result)
            changes=list(changes)+semantic
        except Exception as exc:
            problems.append('pipeline: '+str(exc)[:200])
            try:
                with Image.open(path) as im:width,height=im.size
            except Exception:
                return
            result={'components':{},'pins':{},'nets':{}}
            try:
                result=merge(records[path.stem]);result=to_bottom_left(result,height)
            except Exception as inner:
                problems.append('merge: '+str(inner)[:200])
        try:
            write_case(final/(path.stem+'_Pred.json'),result,width,height,problems,changes)
        except Exception as exc:
            problems.append('write: '+str(exc)[:200])
            write_json(final/(path.stem+'_Pred.json'),{'components':{},'pins':{},'nets':{}})
        write_json(diag/(path.stem+'_cv.json'),{'changes':changes,'problems':problems})
    save()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while index<len(jobs) or pending:
            while not stop and index<len(jobs) and len(pending)<workers:
                if deadline-time.monotonic()<timeout+20:stop='Run budget';break
                path,box,i,focus=jobs[index];index+=1;calls+=1
                dest=diag/(path.stem+f'_tile_{i}.json');dest.parent.mkdir(parents=True,exist_ok=True)
                if dest.exists():dest.unlink()
                pending[pool.submit(run_tile,path,box,dest,timeout,focus,scales.get(path.stem,1))]=(path,i,focus)
            if not pending:break
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for f in done:
                path,i,focus=pending.pop(f);response=f.result();usages.append(response.get('usage'))
                response['focus']=focus
                write_json(diag/(path.stem+f'_tile_{i}.json'),response)
                status={'case':path.stem,'tile':i,'focus':focus,'elapsed_seconds':response['elapsed_seconds'],'total_tokens':(response.get('usage') or {}).get('total_tokens',0)}
                try:
                    if 'error' in response:failed_api+=1;raise ValueError(response['error'])
                    new,errors=decode(response)
                    for record in new:record['view_key']=json.dumps(response.get('crop'))
                    if focus and focus.get('mode')=='symbols':
                        new=accept_review(new,focus,merge(records[path.stem]),records[path.stem])
                    elif focus and focus.get('mode') not in {'ports','unmarked'}:
                        new=[r for r in new if r['id']==focus['id'] and r['component']['type']=='box']
                        for r in new:r['quality']+=100000
                    records[path.stem].extend(new)
                    status.update(status='valid' if new else 'empty',components=len(new),discarded_records=errors)
                except Exception as e:status.update(status='failed',error=str(e))
                # A malformed tile must not silently erase a whole circuit region.
                # A truncated answer is a coverage problem, not a transient one: the
                # same request would truncate again, so split the area instead and
                # let each half fit inside the response budget.
                original=next(j for j in jobs if j[0]==path and j[2]==i)
                retry_key=(path.stem,json.dumps(original[1]),json.dumps(focus,sort_keys=True))
                truncated=bool(response.get('salvaged')) or response.get('finish_reason') not in {None,'stop'}
                retryable=status['status']=='failed' or status.get('discarded_records') or bool(response.get('salvaged'))
                if retryable and retry_key not in retried:
                    retried.add(retry_key)
                    pieces=subdivide(original[1]) if truncated and not focus else [original[1]]
                    for piece in pieces:
                        jobs.append((path,piece,10000+len(jobs),focus))
                    status['retry_scheduled']=len(pieces)
                    status['subdivided']=len(pieces)>1
                elif status['status']=='empty' and not focus and len(response.get('boxes') or [])>=8:
                    # CV saw many symbol rectangles yet the model reported nothing:
                    # the overlay is the prime suspect, so re-ask without it.
                    blank_key=(path.stem,json.dumps(original[1]),'unmarked')
                    if blank_key not in retried:
                        retried.add(blank_key)
                        jobs.append((path,original[1],10000+len(jobs),{'mode':'unmarked'}))
                        status['unmarked_retry']=True
                statuses.append(status)
                if failed_api>=6 and not any(records.values()):stop='Repeated API failures'
                finalize(path);save();print(f"[hybrid] {path.stem} tile {i}: {status['status']}",flush=True)
            if not pending and index==len(jobs) and not focus_added and not stop:
                focus_added=True
                if os.environ.get('LLM_IC_REFINE','1')=='1':
                    for path in images:
                        result=merge(records[path.stem])
                        with Image.open(path) as im:
                            w,h=im.size
                            result,_=refine(result,im)
                        for cid,c in result['components'].items():
                            if c['type']!='box':continue
                            x1,y1,x2,y2=c['bbox'];box=[max(0,x1-100),max(0,y1-100),min(w,x2+100),min(h,y2+100)]
                            jobs.append((path,box,1000+len(jobs),{'id':cid,'name':c['Name'],'bbox':c['bbox']}))
            elif not pending and index==len(jobs) and focus_added and not symbols_added and not stop:
                symbols_added=True
                if os.environ.get('LLM_SYMBOL_REVIEW','1')=='1':
                    for path in images:
                        with Image.open(path) as im:
                            result,_=refine(merge(records[path.stem]),im)
                            proposed=review_jobs(result,im.size,records[path.stem])
                            for box,focus in router.filter(path,result,records[path.stem],proposed):
                                jobs.append((path,box,2000+len(jobs),focus))
                            for box,focus in port_review_jobs(im):
                                jobs.append((path,box,3000+len(jobs),focus))
    for path in images:finalize(path)
    save()
    if not any(records.values()):raise SystemExit(1)


if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--worker':
        from tile_model import recognize
        try:
            scale=int(sys.argv[6]) if len(sys.argv)>6 else 1
            response=recognize(sys.argv[2],json.loads(sys.argv[3]),json.loads(sys.argv[5]),scale)
        except Exception as e:response={'error':str(e).replace(os.environ.get('LLM_API_KEY','NONSECRET'),'[REDACTED]'),'usage':None}
        write_json(Path(sys.argv[4]),response)
    else:
        main()
