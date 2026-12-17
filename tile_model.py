import base64
import io
import json
import os
import urllib.request
import urllib.error
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from vision import masks,rectangles,tips,capacitor_boxes,pin_slots
from symbol_geometry import diode_boxes


def image_url(im):
    stream=io.BytesIO();im.save(stream,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(stream.getvalue()).decode('ascii')


def recognize(path, box, focus=None, scale=1):
    with Image.open(path) as im: crop=im.convert('RGB').crop(box)
    w,h=crop.size;red,green=masks(crop)
    rects=rectangles(red)+capacitor_boxes(red);points=tips(red,green).tolist();diodes=diode_boxes(red)
    overlay=crop.copy();draw=ImageDraw.Draw(overlay)
    font=ImageFont.load_default(size=12)
    def label(x,y,text,color):
        b=draw.textbbox((x,y),text,font=font);draw.rectangle(b,fill='white');draw.text((x,y),text,font=font,fill=color)
    for i,r in enumerate(rects,1):
        draw.rectangle(r,outline='#b000b0',width=1);label(r[0],max(0,r[1]-14),f'B{i}','#b000b0')
    for i,(x,y) in enumerate(points,1):
        draw.ellipse((x-2,y-2,x+2,y+2),fill='#00a0bb');label(x+3,y+2,f'P{i}','#007788')
    for i,r in enumerate(diodes,1):
        draw.rectangle(r,outline='#dd8800',width=1);label(r[0],max(0,r[1]-16),f'D{i}','#aa6600')
    norm=lambda x,y:[round(x*1000/w),round(y*1000/h)]
    anchors={'boxes':{i+1:norm(r[0],r[1])+norm(r[2],r[3]) for i,r in enumerate(rects)},
             'tips':{i+1:norm(*p) for i,p in enumerate(points)}}
    prompt=Path(__file__).with_name('tile_prompt.txt').read_text(encoding='utf-8').replace('{anchors}',json.dumps(anchors,separators=(',',':')))
    if diodes:prompt+='\nOrange D<number> anchors mark diode/LED triangle bodies. For each d/led include diode_id (integer) selecting its own core, or null if none. Match the nearby printed designator carefully: adjacent LEDs can face opposite ways. Do NOT assign the same D anchor twice. Core anchors: '+json.dumps({i+1:norm(b[0],b[1])+norm(b[2],b[3]) for i,b in enumerate(diodes)})
    if focus and not focus.get('mode'):
        import difflib
        library=json.loads(Path(__file__).with_name('ic_library.json').read_text(encoding='utf-8'))
        name=focus.get('name') or ''
        names=[name] if name in library else difflib.get_close_matches(name,library,n=3,cutoff=.65)
        hints={n:library[n] for n in names}
        prompt+='\nFOCUSED SECOND PASS: Return ONLY component '+focus['id']+'. Independently read the visible model text and EVERY pin number and name, including gray unconnected tips. Do not include adjacent components. Map each printed number to the contact on the SAME row and side of the body; never number by reading order. Select the exact body box_id. Reference library candidates may be WRONG; visible text takes priority: '+json.dumps(hints,ensure_ascii=False)
    slots=None
    if focus and focus.get('bbox') and not focus.get('mode'):
        b=focus['bbox'];local=[b[0]-box[0],b[1]-box[1],b[2]-box[0],b[3]-box[1]]
        slots=pin_slots(crop,local)
        if slots:
            overlay=crop.copy();draw=ImageDraw.Draw(overlay)
            for key,(x,y) in slots.items():
                tx=max(0,x-60) if key.startswith('L') else min(w-25,x+25)
                ty=max(0,y-7)
                draw.line((tx+18,y,x,y),fill='#009acc',width=1)
                label(tx,ty,key,'#007788')
            prompt='''Read ONE IC/connector from the original image and slot-labelled view. Output ONLY a JSON object {"name":"visible model text","pins":[{"slot":"L1","number":"visible pin number","name":"visible pin name"}]}.
Slot IDs L1,L2,... and R1,R2,... are artificial spatial row identifiers, ordered TOP TO BOTTOM on the left and right. T/B are top/bottom, ordered LEFT TO RIGHT. They are NOT electrical pin numbers. Include each provided slot exactly once, including unconnected pins. Read the actual number next to its red stem and actual name INSIDE the body on that same row. Never infer numbers from row order. Keep repeated names (e.g. GND) as separate pins. Do not include adjacent components. Do not return coordinates. Ignore unrelated text, cyan labels and adjacent symbols. The original image is authoritative. Component designator: '''+focus['id']+'. Slots: '+json.dumps({k:norm(*v) for k,v in slots.items()})
            crop=crop.resize((w*2,h*2));overlay=overlay.resize((w*2,h*2))
    if focus and focus.get('mode')=='symbols':
        kinds=focus.get('types',{})
        compact_safe=bool(focus.get('ids')) and all(kinds.get(cid) in {'r','c','l','d','switch'} for cid in focus['ids'])
        if os.environ.get('LLM_COMPACT_AUDIT','0')=='1' and compact_safe:
            overlay=crop.copy();draw=ImageDraw.Draw(overlay)
            for i,r in enumerate(rects,1):
                draw.rectangle(r,outline='#b000b0',width=1);label(r[0],max(0,r[1]-14),f'B{i}','#b000b0')
            for i,r in enumerate(diodes,1):
                draw.rectangle(r,outline='#dd8800',width=1);label(r[0],max(0,r[1]-16),f'D{i}','#aa6600')
            prompt='''Audit ONLY the requested circuit designators in two views of the SAME crop (original and anchor overlay). Read the visible text independently; never invent hidden values. Return compact JSON {"components":[{"id":"visible requested designator","type":"r","name":"visible model or designator","value":null,"box_id":null,"diode_id":null,"bbox":[0,0,1,1]}]}. Do NOT output pins or nets: they are preserved and traced separately.
Types: r,c,l,d,led,switch,box,pin,net_input,net_output. For r/c/l, name equals id and value is the exact printed parameter string, or null when absent. For switch, name is the printed part model or null (never the designator) and value is the printed parameter or null. Preserve case, units, punctuation (including decimal commas such as 3,3V), spaces and Unicode; never normalise or round. For box, name is the printed chip/connector model, never its designator; value=null. For d/led use the visible part model as name, or null when the sheet prints none. Do not swap adjacent labels.
bbox is the complete symbol body excluding text and long leads, [left,top,right,bottom], normalized 0..1000 within THIS crop. LED bbox includes both light-emission arrows; diode includes its bars and triangle; switch includes both contacts and entire moving blade. Select integer box_id for a matching purple B rectangle on r/c/box, otherwise null. Select integer diode_id for the matching orange D core on d/led, otherwise null. Always include bbox even with anchors. Include every requested ID exactly once and no others. Ignore artificial anchor labels as circuit text.
Requested IDs: '''+json.dumps(focus['ids'],ensure_ascii=False)+'\nB rectangles: '+json.dumps(anchors['boxes'],separators=(',',':'))+'\nD cores: '+json.dumps({i+1:norm(b[0],b[1])+norm(b[2],b[3]) for i,b in enumerate(diodes)},separators=(',',':'))
        prompt+='''\nLOCAL SYMBOL AUDIT. Carefully inspect the magnified crop. Return ONLY the requested designators listed below. Correct their model, value, type, association to the actual symbol, and complete symbol bbox. Do not copy the previous estimate. LED bbox MUST include BOTH the diode body AND its two light-emission arrows, excluding long terminal leads and text. Diode bbox includes its bars and triangle, excluding leads. Switch bbox includes both contacts and the entire moving blade. For R/C use the correct B anchor adjacent to that designator: trace the designator's placement, do not swap neighboring R/C. For connectors read the exact model text including spaces, punctuation and capitalization; designator is NOT model text. Preserve visible net signal labels in value for net_input/net_output. Return no unrequested components. Requested IDs: '''+json.dumps(focus['ids'],ensure_ascii=False)
        crop=crop.resize((w*3,h*3));overlay=overlay.resize((w*3,h*3))
    if focus and focus.get('mode')=='unmarked':
        # A crowded anchor overlay can make the model answer "no components".
        # Re-ask on the untouched crop before accepting an empty region.
        views=[crop]
        prompt=prompt.replace('Read every circuit symbol in these TWO views of the SAME image crop. The first is original; second has artificial purple B<number> rectangle anchors and cyan P<number> pin contact labels.',
                              'Read every circuit symbol in this image crop. No anchors are drawn; report your own bbox and pin points.')
        prompt=prompt.replace('If a purple rectangle exactly belongs to this symbol, set box_id to its number; otherwise null. For pins touching cyan P labels set tip_id to that number; otherwise null and supply point.',
                              'Set box_id and tip_id to null; always supply bbox and point.')
    if focus and focus.get('mode')=='ports':
        b=focus['shape']['bbox'];local=[b[0]-box[0],b[1]-box[1],b[2]-box[0],b[3]-box[1]]
        overlay=crop.copy();draw=ImageDraw.Draw(overlay);draw.rectangle(local,outline='cyan',width=2)
        prompt='Read the signal label belonging to the closed pentagonal arrow port marked cyan. The first view is unmarked. Text may be rotated. Return ONLY JSON {"label":"exact printed signal label"}. Do not read neighboring resistor values or pin labels. If no signal label is visible return {"label":null}. Preserve capitalization, plus and minus signs.'
        crop=crop.resize((w*3,h*3));overlay=overlay.resize((w*3,h*3))
    if focus:
        # Cap magnification: a 3x crop should not become a multi-megapixel upload.
        cap=int(os.environ.get('LLM_REVIEW_MAX_SIDE','1200')) if focus.get('mode')=='symbols' else 1000
        crop.thumbnail((cap,cap));overlay.thumbnail((cap,cap))
    if scale>1 and not focus:
        # A whole small sheet in one tile makes printed text unreadable. Enlarging
        # the crop only changes sampling density: every coordinate stays normalised
        # to the same 0..1000 grid, so downstream decoding is unaffected.
        size=(w*scale,h*scale)
        crop=crop.resize(size,Image.Resampling.LANCZOS);overlay=overlay.resize(size,Image.Resampling.LANCZOS)
    views=[crop,overlay] if not (focus and focus.get('mode')=='unmarked') else [crop]
    if os.environ.get('LLM_SINGLE_VIEW','0')=='1' or (os.environ.get('LLM_SINGLE_VIEW','0')=='symbols' and focus and focus.get('mode')=='symbols'):
        views=[overlay]
        prompt=prompt.replace('Read every circuit symbol in these TWO views of the SAME image crop. The first is original; second has artificial purple B<number> rectangle anchors and cyan P<number> pin contact labels.',
                              'Read every circuit symbol in this image crop with artificial purple B<number> rectangle anchors and cyan P<number> pin contact labels.')
    if focus and (slots or focus.get('mode')=='ports'):
        views=[overlay]
        prompt=prompt.replace('original image and slot-labelled view','slot-labelled image').replace('The first view is unmarked. ','')
    content=[{'type':'text','text':prompt}]+[{'type':'image_url','image_url':{'url':image_url(im)}} for im in views]
    payload=dict(model=os.environ['LLM_MODEL'],temperature=0,
        max_tokens=int(os.environ.get('LLM_MAX_TOKENS','16384')),
        enable_thinking=False,messages=[{'role':'user','content':content}])
    request=urllib.request.Request(os.environ['LLM_BASE_URL'].rstrip('/')+'/chat/completions',
        data=json.dumps(payload,ensure_ascii=False).encode('utf-8'),
        headers={'Authorization':'Bearer '+os.environ['LLM_API_KEY'],'Content-Type':'application/json'})
    try:
        timeout=float(os.environ.get('LLM_REQUEST_TIMEOUT','170'))
        with urllib.request.urlopen(request,timeout=timeout) as response:response=json.load(response)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: '+e.read().decode('utf-8',errors='replace')[:1500]) from None
    usage=response.get('usage')
    choice=response['choices'][0]
    return {'text':choice['message'].get('content') or '', 'finish_reason':choice.get('finish_reason'),'usage':usage,
            'boxes':rects,'tips':points,'diodes':diodes,'crop':box,'pin_slots':slots,'focus':focus}
