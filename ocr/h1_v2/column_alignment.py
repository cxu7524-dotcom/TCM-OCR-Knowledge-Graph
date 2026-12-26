"""Read-only H1-v2 evidence. A failed association never rewrites a Block."""
from __future__ import annotations

import hashlib
import json
import re

from ._column_dp import DEFAULT, align, visual

VERSION = "h1-columns-2"
_X = ('left', 'right', 'far_left', 'far_right')
_Y = ('up', 'down', 'far_up', 'far_down')
RELATIONS = {*_X, *_Y, *(x+'|'+y for x in _X for y in _Y)}
_CONTROL = r'<\|[^<>\s]+\|>|\[(?:g|s)?MASK\]|<[se]op>|/nothink'
_TOKEN = re.compile(r'<('+'|'.join(map(re.escape, sorted(RELATIONS)))+r')>|\r\n?|\n|'+_CONTROL)


def _hash(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def offsets(raw, parsed, original, current):
    """Raw half-open span per parsed code point. Nulls denote no safe inverse."""
    if any(m[1] not in RELATIONS for m in re.finditer(r'<([a-z_]+\|[a-z_]+)>',raw)):
        raise ValueError('unknown_relation')
    chars, spans, markers, controls = [], [], {}, []
    at = 0
    for token in _TOKEN.finditer(raw):
        for k in range(at, token.start()):
            chars.append(raw[k])
            spans.append([k, k+1])
        if token[1] or token[0].startswith(('\n','\r')):
            markers[len(chars)] = token[1] or ''
            chars.append('\n')
            spans.append(list(token.span()))
        else:
            controls.append(list(token.span()))
        at = token.end()
    for k in range(at, len(raw)):
        chars.append(raw[k])
        spans.append([k,k+1])
    if ''.join(chars) != parsed or parsed.strip() != original:
        raise ValueError('raw_block_mismatch')
    start = len(parsed)-len(parsed.lstrip())
    pieces = []
    for m in re.finditer(r'[^\n]+', original):
        lo, hi = m.span()
        pieces.append(dict(text=m[0], start=lo, end=hi, relation=markers.get(start+lo-1,''),
                           raw_range=[spans[start+lo][0], spans[start+hi-1][1]]))
    return dict(parsed_to_raw=spans, controls=controls, block_in_parsed=[start,start+len(original)],
                search_to_block=[i for i,c in enumerate(current) if not c.isspace()],
                current_to_original=list(range(len(original))) if current==original else None,
                fragments=pieces)


def _quad(box, transform):
    l,t,r,b=box
    return [[sum(a*v for a,v in zip(row,(x,y,1))) for row in transform[:2]]
            for x,y in [(l,t),(r,t),(r,b),(l,b)]]


def _bounds(q):
    xs,ys=zip(*q)
    return [min(xs),min(ys),max(xs),max(ys)]


def _leaf(gray, r, block, off, options):
    import cv2
    import numpy as np
    w,h=map(int,r['half_size'])
    forward=np.asarray(r['forward_transform'],float)
    inverse=np.asarray(r['inverse_transform'],float)
    if (min(w,h)<=0 or w*h>2*gray.size or forward.shape!=(3,3) or inverse.shape!=(3,3)
            or not np.allclose(forward@inverse,np.eye(3),atol=1e-4)
            or not np.allclose(forward[2], [0,0,1])):
        raise ValueError('invalid_transform')
    im=cv2.warpAffine(gray,forward[:2],(w,h),borderValue=255)
    cols,scale=visual(im,r,options)
    pieces=off['fragments']
    rows=_path(gray,r,block,pieces,cols,scale,inverse,options)
    measured=[c for c in cols if c['box']]
    alternatives={}
    scale['equivalent_p2']=len(cols)==len(measured)
    if options['dual'] and not scale['equivalent_p2']:
        info=dict(pitch=scale['pitch'])
        alternatives['P2']=_path(gray,r,block,pieces,measured,info,inverse,options)
        scale['P2']=info
    scale['paths']={name:[{k:c[k] for k in ('source_index','source_ranges','alignment_status',
                      'alignment_score','local_cost','operation')} for c in path]
                    for name,path in [('P1',rows),*alternatives.items()]}
    _agree(rows,alternatives)
    return rows,scale


def _signature(c):
    # These quadrilaterals come from the same measured array and affine
    # matrix. Exact equality is intentional. No path-local ordinals here.
    return (c['parent_block_ref'],c['half_id'],c['source_index'],
            c['original_quad'],c['source_ranges'],
            [(f['start'],f['end'],f['raw_range']) for f in c['fragments']])


def _agree(rows,alternatives):
    for name,path in alternatives.items():
        index={c['source_index']:c for c in path if c['source_index'] is not None}
        for c in rows:
            if c['source_index'] is None or not c['fragments']:
                continue
            other=index.get(c['source_index'])
            if (other is None or other['location_level']!='column' or
                    _signature(other)!=_signature(c)):
                reasons=c['alignment_reasons'] if c['review_required'] else []
                c.update(location_level='half',review_required=True,alignment_status='alignment_review',
                         alignment_reasons=[*reasons,'conflict_'+name])


def _path(gray,r,block,pieces,cols,scale,inverse,options):
    import numpy as np
    parts=[]
    for i,j,k,op,cost,margin in align(cols,pieces,scale,options):
        c=cols[i] if op!='UNMATCHED_TEXT' else None
        measured=bool(c and c['box'])
        fragments=pieces[j:k]
        reason=[]
        if not measured:
            reason.append('missing_column' if c else 'unmatched_text')
        if c and c['conflict']:
            reason.append('overlap_or_width')
        if op=='UNMATCHED_GEOMETRY':
            reason.append('unmatched_ink')
        if op=='MATCH':
            if margin < options['margin']:
                reason.append('ambiguous_path')
            if cost > 4.75:
                reason.append('unlikely_group')
        review=bool(reason)
        box=c['box'] if measured else None
        quad=_quad(box,inverse) if measured else None
        if measured and (not np.isfinite(quad).all() or any(
                x < -2 or y < -2 or x > gray.shape[1]+2 or y > gray.shape[0]+2 for x,y in quad)):
            reason.append('outside_image')
            review=True
        located=op=='MATCH' and not review
        identifier=('R' if r['side']=='right' else 'L')+f'{i+1:02}' if measured else f"{r['region_id']}-gap-{j}-{i}"
        if not measured and fragments:
            op='UNMATCHED_TEXT'
        parts.append(dict(column_id=identifier,source_index=c['source'] if measured else None,
                          half_id=r['half_id'], side=r['side'],
                          physical_column_index=i+1 if measured else None,
                          parent_block_ref=block['block_ref'],line_id=block['line_id'],
                          original_range=[fragments[0]['start'],fragments[-1]['end']] if fragments else None,
                          source_ranges=[[f['start'],f['end']] for f in fragments],
                          fragments=fragments, deskew_bbox=box, original_quad=quad,
                          original_bbox=_bounds(quad) if quad else None,
                          alignment_status='alignment_review' if review else 'aligned' if located else 'empty',
                          location_level='column' if located else 'half' if fragments else 'geometry',
                          alignment_score=margin, local_cost=cost, alignment_reasons=reason or [op],
                          review_required=review, algorithm_version=VERSION, operation=op,
                          visual=c['features'] if c else None))
    # Only actual glyphs are assigned. Intervening newlines stay in the
    # original block and can be included by an exact source range query.
    # A run of unread ink next to an abnormally long unsplit fragment
    # may hide a missing marker. Don't infer the split within that fragment.
    for index,part in enumerate(parts):
        if part['operation']!='UNMATCHED_GEOMETRY':
            continue
        for other in parts[max(0,index-1):index+2]:
            if (other['location_level']=='column' and len(other['fragments'])==1 and
                    len(other['fragments'][0]['text'])*scale['body_pitch'] >
                    1.55*other['visual']['occupied']):
                other.update(alignment_status='alignment_review', location_level='half',
                             review_required=True, alignment_reasons=['possible_merged_text'])
    if [x for p in parts for x in p['fragments']] != pieces:
        raise ValueError('non_partition')
    return parts


def partition_after_edit(original, current, columns):
    """Infer only separators with a unique unchanged adjacent column on at least one side.

    Input columns are (physical IDs, start, end) in the *previous* text. Removed,
    repeated or competing boundaries stay inside one review-only parent segment.
    """
    if not columns or not current.strip():
        return None

    def unique(text, needle):
        pos = text.find(needle)
        return pos if pos >= 0 and text.find(needle, pos+1) < 0 else None

    cuts = []
    for i in range(1, len(columns)):
        _, lo, left = columns[i-1]
        _, right, hi = columns[i]
        gap = original[left:right]
        if not gap or not gap.isspace():
            return None
        anchors = set()
        for a,z in ((lo,right), (left,hi)):
            fragment = original[a:z]
            if unique(original,fragment) != a:
                continue
            start = unique(current, fragment)
            if start is not None:
                anchors.add(start + left-a)
        if len(anchors) == 1:
            pos = anchors.pop()
            if cuts and pos < cuts[-1][2]:
                return None
            cuts.append((i,pos,pos+len(gap)))
    if not cuts and len(columns)>1:
        return None
    spans, groups = {}, []
    prev = start = 0
    for index, end, after in cuts+[(len(columns),len(current),len(current))]:
        if (start >= end or not current[start:end].strip() or
                current[start]=='\n' or current[end-1]=='\n'):
            return None
        ids = [cid for group,_,_ in columns[prev:index] for cid in group]
        spans['+'.join(ids)] = [start,end]
        groups.append(ids)
        prev,start = index,after
    return dict(spans=spans, groups=groups)


def _merge_uncertain(rows, written, groups):
    """Only contiguous runs of physical IDs in original order may be grouped."""
    if (not isinstance(groups,list) or any(not isinstance(g,list) or not g for g in groups)
            or [key for g in groups for key in g] != [c['column_id'] for c in written]):
        raise ValueError('edited_text')
    drop = set()
    offset = 0
    for group in groups:
        members = written[offset:offset+len(group)]
        offset += len(group)
        if len(members)==1:
            continue
        first,last = members[0],members[-1]
        drop.update(c['column_id'] for c in members[1:])
        first.update(column_id='+'.join(group), merged_columns=list(group),
                     original_range=[first['original_range'][0],last['original_range'][1]],
                     fragments=[frag for c in members for frag in c['fragments']],
                     operation='MERGED_EDIT', location_level='half', review_required=True,
                     alignment_status='alignment_review', alignment_reasons=['edited_column_boundary'],
                     physical_column_index=None, source_index=None, deskew_bbox=None,
                     original_bbox=None, original_quad=None, alignment_score=None, local_cost=None, visual=None)
    rows[:] = [r for r in rows if r['column_id'] not in drop]


def _column_spans(rows, original, current, saved):
    """Only a saved partition can disambiguate inserted or removed line breaks."""
    if saved is not None:
        spans = saved.get('spans')
    else:
        # Older corrections only saved the parent block. Match its nonempty
        # lines in order, preserving the OCR grouping (several lines per column).
        lines = [m.span() for m in re.finditer(r'[^\n]+', current)]
        if len(lines) != sum(len(c['fragments']) for c in rows):
            raise ValueError('edited_text')
        spans = {}
        i = 0
        for c in rows:
            j = i + len(c['fragments'])
            spans[c['column_id']] = [lines[i][0], lines[j-1][1]]
            i = j

    if not isinstance(spans, dict) or len(spans) != len(rows):
        raise ValueError('edited_text')
    prev = prev_orig = 0
    for c in rows:
        span = spans.get(c['column_id'])
        if not (isinstance(span, list) and len(span) == 2 and all(type(x) is int for x in span)):
            raise ValueError('edited_text')
        start, end = span
        lo, hi = c['original_range']
        if (not prev <= start < end <= len(current) or not current[start:end].strip()
                or current[start] == '\n' or current[end-1] == '\n'
                or current[prev:start] != original[prev_orig:lo]):
            raise ValueError('edited_text')
        prev, prev_orig = end, hi
    if prev != len(current) or prev_orig != len(original):
        raise ValueError('edited_text')
    return spans


def _project_edits(rows, off, original, current, saved):
    """Keep measured geometry and confidence tied to the immutable OCR snapshot."""
    if not (isinstance(saved, dict) and saved.get('text') == current and saved.get('original') == original):
        if original == current:
            return
        saved = None
    written = [c for c in rows if c['fragments']]
    if not saved and original.count('\n') != current.count('\n'):
        columns = [([c['column_id']], *c['original_range']) for c in written]
        saved = partition_after_edit(original, current, columns)
        if not saved:
            raise ValueError('edited_text')
    if saved and 'groups' in saved:
        _merge_uncertain(rows, written, saved['groups'])
        written = [c for c in rows if c['fragments']]
    spans = _column_spans(written, original, current, saved)
    inverse = [None] * len(current)
    pieces = []
    prev = prev_orig = 0
    for c in written:
        lo, hi = c['original_range']
        start, end = spans[c['column_id']]
        inverse[prev:start] = range(prev_orig, lo)
        if not c.get('merged_columns') and original[lo:hi] == current[start:end]:
            shift = start - lo
            inverse[start:end] = range(lo, hi)
            fragments = [dict(f, start=f['start']+shift, end=f['end']+shift) for f in c['fragments']]
        else:
            # Preserve column membership without claiming original raw-token
            # offsets or direction markers for corrected characters.
            fragments = [dict(text=m[0], start=start+m.start(), end=start+m.end(),
                              relation='', raw_range=None)
                         for m in re.finditer(r'[^\n]+', current[start:end])]
        c.update(fragments=fragments, source_ranges=[[f['start'], f['end']] for f in fragments])
        pieces.extend(fragments)
        prev, prev_orig = end, hi
    off.update(fragments=pieces, current_to_original=inverse)


def _fallback(b,r,reason):
    return dict(column_id='fallback-'+b['line_id'],half_id=r.get('half_id'),side=r.get('side'),
                physical_column_index=None, parent_block_ref=b['block_ref'], line_id=b['line_id'],
                source_ranges=[[0,len(b['text'])]] if b['text']==(b.get('text_original') or b['text']) else [],
                fragments=[],display_text=b['text'],deskew_bbox=None,original_quad=None,original_bbox=None,
                alignment_status='alignment_review',location_level='half',alignment_score=None,
                alignment_reasons=[reason],review_required=True,algorithm_version=VERSION,
                operation='UNMATCHED_TEXT')


def derive(page, blocks, version, image_bytes):
    """Pure projection from a single immutable snapshot. No persistent cache."""
    import cv2
    import numpy as np
    options=DEFAULT
    detail=(page.get('layout') or {}).get('detail') or {}
    regions=detail.get('raw_regions') or []
    idx={}; columns=[]; maps={}; measures={}
    for r in regions:
        if r.get('accepted_for_main_text'):
            idx.setdefault(r.get('block_ref'),[]).append(r)
    digest=hashlib.sha256(image_bytes).hexdigest() if image_bytes else None
    gray=None
    if digest and digest==detail.get('image_sha256'):
        gray=cv2.imdecode(np.frombuffer(image_bytes,np.uint8),cv2.IMREAD_GRAYSCALE)
        if gray is not None and gray.shape!=(page['height'],page['width']):
            gray=None
    saved=detail.get('collated_columns') or {}
    key=_hash([VERSION,options,digest,version,regions,blocks,detail.get('image_sha256'),saved])
    if any(b.get('text_original') and b['text_original']!=b['text'] for b in blocks):
        key=_hash([key,'edited-partition-2'])
    display=0
    for b in blocks:
        if b.get('kind')=='small_column_evidence':
            continue
        ref=b['block_ref']
        candidates=idx.get(ref,[])
        r=candidates[0] if len(candidates)==1 else {}
        try:
            if not r or not r.get('raw_text') or r.get('region_type')!='body':
                raise ValueError('missing_record')
            base=b.get('text_original') or b['text']
            off=offsets(r['raw_text'],r['parsed_text'],base,b['text'])
            off['display_start']=display
            off['text_hash']=_hash(b['text'])
            off['original_hash']=_hash(base)
            off['line_id']=b['line_id']
            maps[ref]=off
            if gray is None:
                raise ValueError('image_unavailable')
            rows,measures[ref]=_leaf(gray,r,b,off,options)
            entry = saved.get(ref) if isinstance(saved,dict) else None
            if base != b['text'] and isinstance(saved,dict) and ref in saved and (
                    not isinstance(entry,dict) or entry.get('text') != b['text'] or entry.get('original') != base):
                raise ValueError('edited_text')
            _project_edits(rows,off,base,b['text'],entry)
        except (ValueError, KeyError, TypeError, OverflowError, IndexError, cv2.error, AssertionError) as exc:
            reason=str(exc) if isinstance(exc, ValueError) and str(exc) in (
                'unknown_relation','edited_text','image_unavailable','missing_record','raw_block_mismatch') else 'invalid_geometry'
            rows=[_fallback(b,r,reason)]
        for row in rows:
            row['reading_order']=len(columns)
            row['parent_bbox']=b.get('bbox')
            row['parent_quad']=r.get('original_quad')
            row['source_hash']=b.get('source_hash')
            columns.append(row)
        display+=len(b['text'])+1
    return dict(page_id=page['page_id'],content_version=version,algorithm_version=VERSION,
                image_sha256=digest,identity=key,columns=columns,maps=maps,measurements=measures,
                body_barriers=detail.get('body_barriers',[]),offset_unit='unicode_codepoint',
                review_count=sum(c['review_required'] for c in columns))


def locate(alignment, blocks, *, page_id, block_ref, block_raw_range=None, quote=None, content_version=None):
    """Resolve one parent only. An ambiguous quote never selects its first occurrence."""
    def fail(why,block=None):
        return dict(evidence_boxes=[dict(bbox=block['bbox'],location_level='half')] if block else [],
                    location_level='half' if block else 'none',alignment_status='alignment_review',
                    source_ranges=[],review_reason=why)
    if page_id!=alignment.get('page_id'):
        return fail('page_mismatch')
    matches=[b for b in blocks if b.get('block_ref')==block_ref or b.get('line_id')==block_ref]
    if len(matches)!=1:
        return fail('unknown_block')
    b=matches[0]
    if content_version is not None and content_version!=alignment.get('content_version'):
        return fail('stale_version',b)
    ref=b['block_ref']
    off=alignment['maps'].get(ref)
    if (not off or off.get('text_hash')!=_hash(b['text']) or off['current_to_original'] is None
            or off.get('original_hash')!=_hash(b.get('text_original') or b['text'])):
        return fail('edited_or_missing',b)
    s=b['text']
    if len(off['current_to_original']) != len(s):
        return fail('unmapped_range',b)
    compact=lambda v: ''.join(v.split())
    if block_raw_range is None:
        needle=compact(quote or '')
        text=compact(s)
        pos=text.find(needle)
        if not needle or pos<0 or text.find(needle,pos+1)>=0:
            return fail('ambiguous_quote',b)
        inv=off['search_to_block']
        block_raw_range=[inv[pos],inv[pos+len(needle)-1]+1]
    if not (isinstance(block_raw_range,(list,tuple)) and len(block_raw_range)==2 and
            all(type(v) is int for v in block_raw_range) and 0<=block_raw_range[0]<block_raw_range[1]<=len(s)):
        return fail('invalid_range',b)
    lo,hi=block_raw_range
    if quote and compact(s[lo:hi])!=compact(quote):
        return fail('quote_mismatch',b)
    boxes=[]; covered=set()
    for c in alignment['columns']:
        if c['parent_block_ref']!=ref:
            continue
        hits=[[max(lo,a),min(hi,e)] for a,e in c['source_ranges'] if a<hi and e>lo]
        if not hits:
            continue
        # Null glyph offsets are permitted for a saved, single-column edit.
        # A merged segment must never borrow a constituent column's box.
        if (c['location_level']!='column' or c.get('merged_columns') or not c.get('original_bbox')
                or not c.get('original_quad')):
            return fail('uncertain_alignment',b)
        for a,e in hits:
            covered.update(range(a,e))
        boxes.append(dict(column_id=c['column_id'],quad=c['original_quad'],bbox=c['original_bbox'],
                          source_ranges=hits,location_level='column'))
    if not boxes or any(i not in covered and not s[i].isspace() for i in range(lo,hi)):
        return fail('unmapped_range',b)
    return dict(evidence_boxes=boxes,location_level='column',alignment_status='aligned',
                source_ranges=[[lo,hi]],review_reason=None,block_ref=ref,content_version=alignment['content_version'])
