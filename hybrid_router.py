"""Experimental consensus gate: local model assists LLM, never supplies text/GT."""
from local_detector import iou

def skip_redundant_review(focus,result,observations,proposals):
    reasons={}
    for cid in focus.get('ids',[]):
        c=result['components'].get(cid,{})
        if c.get('type') not in {'r','c'}:
            return False,{'reason':'complex_or_unsupported_symbol'}
        peers=[r for r in observations if r['id']==cid and r['quality']<100000]
        if len({r.get('view_key') for r in peers if r.get('view_key')})<2:
            return False,{'reason':'insufficient_distinct_views'}
        if not c.get('value') or any(any(r['component'].get(k)!=c.get(k) for k in ('type','Name','value')) for r in peers):
            return False,{'reason':'text_conflict_or_missing'}
        if any(max(abs(a-b) for a,b in zip(r['component']['bbox'],c['bbox']))>8 for r in peers):
            return False,{'reason':'geometry_conflict'}
        # Preserve audits near potentially ambiguous, tightly packed neighboring symbols.
        box=c['bbox'];cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
        for oid,other in result['components'].items():
            if oid==cid or other['type'] not in {'r','c','led','d'}:continue
            b=other['bbox'];ox=(b[0]+b[2])/2;oy=(b[1]+b[3])/2
            if abs(cx-ox)<45 and abs(cy-oy)<45:return False,{'reason':'crowded_labels'}
        matches=[p for p in proposals if p.get('competition_type')==c['type'] and p['confidence']>=.9
                 and iou(p['bbox'],box)>=.7 and max(abs(a-b) for a,b in zip(p['bbox'],box))<=8]
        if len(matches)!=1:return False,{'reason':'local_detector_disagrees'}
        reasons[cid]={'distinct_views':len({r['view_key'] for r in peers if r.get('view_key')}),
                      'detector_confidence':matches[0]['confidence']}
    return bool(reasons),reasons
