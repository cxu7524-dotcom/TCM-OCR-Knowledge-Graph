"""Server-supplied, versioned checks of local glyphs. No semantic approvals."""
from __future__ import annotations

from copy import deepcopy
from math import isfinite

from ..semantic_card.protocol import fingerprint
from .anchors import inside, intersects


def box(value):
    if (isinstance(value,(tuple,list)) and len(value)==4
            and all(type(x) in (int,float) and isfinite(x) and x>=0 for x in value)
            and value[0]<value[2] and value[1]<value[3]):
        return list(value)
    return None


def subtract(spans, checked):
    """Only the intersection is cleared. Keep both sides of a partly checked segment."""
    for point in checked:
        rest = []
        for a,b in spans:
            if not intersects((a,b),point):
                rest.append((a,b))
                continue
            if a<point[0]:
                rest.append((a,point[0]))
            if b>point[1]:
                rest.append((point[1],b))
        spans = rest
    return spans


def revision(layout, item):
    return fingerprint([layout.ident, layout.text_hash, layout.layout_hash,
                        item.get('image_versions',{}), item.get('open_end',False)])


def _accept(layout, record, verify):
    if not layout.ocr or not callable(verify):
        return 'no_trusted_source'
    if not isinstance(record,dict) or not all(
            isinstance(record.get(key),str) and record[key].strip()
            for key in ('source','review_id','block_ref','page_id','text','source_version')):
        return 'incomplete_record'
    if record['source_version']!=layout.source_version:
        return 'stale_source'
    ref = record['block_ref']
    if ref not in layout.by_ref:
        return 'unknown_block'
    b = layout.blocks[layout.by_ref[ref]]
    a,z = record.get('start'),record.get('end')
    if (b['page_id']!=record['page_id'] or type(a) is not int or type(z) is not int
            or not 0<=a<z<=len(b['text']) or b['text'][a:z]!=record['text']):
        return 'anchor_mismatch'
    bbox = box(record.get('bbox'))
    boxes = [box(b['bbox'])]
    for track,seg in zip(b['segments'], b['segment_provenance'],strict=True):
        if inside((a,z),track[2:4]):
            boxes.append(box(seg.get('bbox')))
    if not bbox or bbox not in boxes:
        return 'unverified_coordinates'
    try:
        if verify(deepcopy(record)) is not True:
            return 'source_rejected'
    except Exception:
        return 'source_unavailable'
    return b['offset']+a,b['offset']+z


def apply_regions(layout,item,records=(),verify=None):
    """Ignore item/model booleans. Only an injected server resolver may attest a record."""
    layout.source_version = revision(layout,item)
    layout.scope_flags = tuple(layout.uncertain_regions)
    layout.checked, layout.check_log, layout.rejected = [], [], []
    for index,r in enumerate(records):
        result = _accept(layout,r,verify)
        if isinstance(result,str):
            layout.rejected.append(dict(index=index,reason=result))
            continue
        layout.checked.append(result)
        layout.check_log.append({k:r[k] for k in (
            'review_id','source','source_version','page_id','block_ref','bbox','start','end','text')})
    layout.uncertain_regions = subtract(layout.uncertain_regions,layout.checked)


def scope_risk(layout,point):
    # A local correction may clear glyph risk. It cannot certify a semantic boundary.
    return any(intersects(point,flag) for flag in getattr(layout,'scope_flags',layout.uncertain_regions))


def verified(layout,point):
    return bool(point and not subtract([point],getattr(layout,'checked',())))
