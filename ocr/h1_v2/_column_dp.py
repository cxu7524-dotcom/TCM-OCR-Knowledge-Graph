"""Column evidence only. All inputs are existing pixels, geometry and reading markers."""
from __future__ import annotations

import math
import statistics

import cv2
import numpy as np


def _longest(bits):
    edges = np.diff(np.r_[0, bits.astype(np.int8), 0])
    return int(max(np.flatnonzero(edges < 0) - np.flatnonzero(edges > 0), default=0))


def _stroke_map(gray, pitch):
    background = cv2.GaussianBlur(gray, (0, 0), max(2., .19 * pitch))
    delta = cv2.subtract(background, gray)
    low = delta > 13
    sample = delta[low]
    contrast = float(np.clip(np.percentile(sample, 88) if sample.size else 80, 55, 170))
    mask = (delta >= max(29, contrast * .42)).astype('uint8')
    k = max(15, round(1.55 * pitch))
    for size in ((k, 1), (1, k)):
        lines = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones(size, 'uint8'))
        mask[cv2.dilate(lines, np.ones((3, 3), 'uint8')) > 0] = 0
    return mask, contrast


def _measure(mask, box, pitch):
    x, y, r, b = [round(v) for v in box]
    margin = max(1, round(.08 * (r-x)))
    crop = mask[y:b, x+margin:r-margin]
    if min(crop.shape) < 2:
        raise ValueError("invalid column")
    h, w = crop.shape
    # Smooth watermark contours are less likely to have several independent
    # stroke starts on both axes within the same glyph-sized neighbourhood.
    count, _, cc, _ = cv2.connectedComponentsWithStats(crop, connectivity=8)
    sizes = cc[1:]
    plausible = (sizes[:, 4] >= max(3, pitch**2 * .002)) & (sizes[:, 2] < pitch) & (sizes[:, 3] < 1.8*pitch)
    starts = (crop[:, 1:] > crop[:, :-1]).sum(1)
    rises = (crop[1:] > crop[:-1]).sum(1)
    profile = crop.sum(1)
    width = max(4, int(.38 * pitch))
    active = (profile >= max(2, .06*w)) & (starts >= 2)
    running = np.convolve(active, np.ones(min(h, width)), 'same')
    occupied = running >= max(2, width * .28)
    yy = np.flatnonzero(occupied)
    span = [int(yy[0])+y, int(yy[-1])+1+y] if len(yy) else []
    split = w//2
    tracks = [int((part.sum(1) >= 2).sum()) for part in (crop[:, :split], crop[:, split:])]
    # Compact projections, in image order. Only evidence; no estimated character boxes.
    def bins(a, n):
        return [int(x.sum()) for x in np.array_split(a, min(n, len(a)))]
    return dict(span=span, occupied=len(yy), longest_gap=_longest(~occupied[yy[0]:yy[-1]+1]) if span else h,
                x_projection=bins(crop.sum(0), 12), y_projection=bins(profile, 40),
                tracks=tracks, components=count-1, glyph_components=int(plausible.sum()),
                stroke_rows=int(active.sum()), rises=int(rises.sum()),
                clear=bool(len(yy) >= .30*pitch and active.sum() >= .12*pitch and
                           rises.sum() >= .28*pitch and plausible.any()))


def visual(gray, region, options=None):
    h, w = gray.shape
    boxes = sorted(region["column_boxes_deskew"], key=lambda b: -(b[0]+b[2]))
    if not boxes or len(boxes) > 100:
        raise ValueError("no usable columns")
    for box in boxes:
        x, y, r, b = box
        if not (0 <= x < r <= w+.01 and 0 <= y < b <= h+.01 and r-x >= 5 and b-y >= 8):
            raise ValueError("invalid geometry")
    pitch = statistics.median(b[2]-b[0] for b in boxes)
    mask, contrast = _stroke_map(gray, pitch)
    result = []

    def add(box, gap=False):
        f = _measure(mask, box, pitch)
        if gap and not f["clear"]:
            return
        if options and f['clear']:
            from ._column_models import tracks
            f['local_tracks']=tracks(mask,box,pitch)
        result.append(dict(box=None if gap else box, probe=box, features=f, conflict=False,
                           source=None if gap else next(j for j,b in enumerate(region['column_boxes_deskew']) if b is box)))

    # Unboxed ink is only an alignment slot. Never publish its search window
    # as a measured column, even when the path through the slot is unique.
    right = min(w, (region.get("frame") or [0, 0, w, h])[2])
    for box in boxes + [None]:
        left = box[2] if box else max(0, (region.get("frame") or [0])[0])
        gap = right-left
        edge = box is boxes[0] or box is None
        # A thin outside strip often contains a running head or binding.
        # Leave a guard band before probing missing outer tracks.
        if gap > (1.30 if edge else .76)*pitch:
            slots = max(1, math.floor(gap/pitch+.15) if edge else round(gap/pitch))
            step = min(pitch, gap/slots) if edge else gap/slots
            anchor = left+step*slots if box is boxes[0] else right
            if slots>100:
                raise ValueError('column spacing')
            for i in range(slots):
                top, bottom = boxes[0][1], boxes[0][3]
                add([anchor-step*(i+1), top, anchor-step*i, bottom], True)
        if box:
            add(box)
            right = box[0]
    for i, c in enumerate(result):
        b = c["probe"]
        c["conflict"] = b[2]-b[0] > 1.60*pitch or b[2]-b[0] < .48*pitch
        if i and b[2]-result[i-1]["probe"][0] > .25*pitch:
            c["conflict"] = result[i-1]["conflict"] = True
    return result, dict(pitch=pitch, contrast=contrast)


DEFAULT = dict(stage=2, dual=True, length=0, visual=True, edge=False,
               weight=1, long_min=7, small=.65, track_gate=.55, edge_gate=.65, margin=1.15)


def boundaries(pieces, options):
    """Signed cost for each boundary. Positive favours changing column."""
    lengths = [len(f['text'].strip()) for f in pieces]
    weights = [0.]
    pairs = {}
    for i in range(1,len(pieces)):
        before, token = (pieces[j]['relation'] for j in (i-1,i))
        prev, cur = lengths[i-1:i+1]
        following = pieces[i+1]['relation'] if i+1<len(pieces) else ''
        large = min(prev,cur)>=3 or max(prev,cur)>=7
        second = True
        if before=='right|down' and token in ('left|up','left'):
            w = -4.4
            pairs[i] = 'short'
        elif token=='left|far_up' and before!='right|down':
            w = 6.4
        elif (options['stage']>=2 and before=='right|down' and token=='left|far_up'
              and min(prev,cur)>=options['long_min']):
            # Balanced lengths support parallel tracks. A longer continuation
            # or another descending run can equally indicate a fresh column.
            w = -5. + (0.,3.,6.,10.5)[min(3,max(0,cur-prev))]
            w = min(6.1,w+3.5*(following=='right|down'))
            pairs[i] = 'long'
        else:
            second = False
            if token in ('left|far_up','far_left|far_up','far_left|up'):
                w = 6.1
            elif token=='left|up':
                w = 2.7 if large else (1.6 if before!='down' and max(prev,cur)>=2 else -.35)
            elif token in ('left','far_left'):
                w = .45 if large else -3.3
            elif not token:
                w = 1.2
            else:
                w = -3.8
        weights.append(w*options['weight'] if second else w)
    return lengths,weights,pairs


def _track_prefix(column, weights, pairs, gate):
    """An internal boundary can keep its ordinary or parallel explanation."""
    strength = column['features'].get('local_tracks',{}).get('score',0.)
    extra = [0.]
    for i, weight in enumerate(weights):
        bias = 0.
        if i in pairs:
            bias = max(-1.5, min(1.5, 3.*(gate-strength)))
            if pairs[i]=='short':
                bias *= .25
            if weight>0:
                bias = max(0., weight+bias)-weight
        extra.append(extra[-1]+bias)
    return extra


def align(columns, pieces, scale, options=None):
    options = options or DEFAULT
    n, m = len(columns), len(pieces)
    if not m or m>512 or n>120:
        raise ValueError("alignment size")
    lengths,weights,pairs=boundaries(pieces,options)
    starts,inside=[0],[0.]
    for k,w in zip(lengths,weights):
        starts.append(starts[-1]+k)
        inside.append(inside[-1]+max(0.,w))
    height = statistics.median(c['probe'][3]-c['probe'][1] for c in columns)
    pitch = scale['pitch']
    ink = [c['features']['occupied'] for c in columns if c['features']['clear']]
    if not ink:
        raise ValueError("no structured ink")
    unit = float(np.clip(sum(ink)/max(1, starts[-1]), .27*pitch, .78*pitch))
    biases = [_track_prefix(c,weights,pairs,options['track_gate']) for c in columns]
    scale.update(body_pitch=unit, line_height=height, weights=weights, pairs={str(i):t for i,t in pairs.items()})

    def penalty(size, expected):
        ratio=abs(math.log((size+1.5)/(expected+1.5)))
        return 2.05*ratio+1.4*max(0.,ratio-.80)

    def edges(i,j):
        if j<m:
            yield i,j+1,5.5+min(3.,lengths[j]*.24),'UNMATCHED_TEXT'
        if i==n:
            return
        c = columns[i]
        f=c['features']
        visible=f['clear']
        yield i+1,j,(5.6 if visible else .08),('UNMATCHED_GEOMETRY' if visible else 'SKIP_COLUMN')
        if not visible or j==m:
            return
        expected=f['occupied']/unit
        bias=biases[i]
        for end in range(j+1,min(m,j+40)+1):
            size=starts[end]-starts[j]
            group=inside[end]-inside[j+1]+max(0.,-weights[j])
            adjustment=bias[end]-bias[j+1]
            # This variant retains raw occupancy. The cheaper of the two
            # explanations is used without dropping a possible column break.
            value=penalty(size,expected)+min(.9,adjustment)
            yield i+1,end,group+value,'MATCH'

    best = np.full((n+1,m+1),np.inf)
    back = np.full_like(best,np.inf)
    parent = {}
    best[0,0]=back[n,m]=0.
    for i in range(n+1):
        for j in range(m+1):
            if not math.isfinite(best[i,j]):
                continue
            for a,b,d,op in edges(i,j):
                value = best[i,j]+d
                if value < best[a,b]:
                    best[a,b]=value
                    parent[a,b]=(i,j,d,op)
    path=[]
    at=(n,m)
    while at!=(0,0):
        i,j,d,op=parent[at]
        path.append((i,j,at[1],d,op))
        at=(i,j)
    chosen={i:(j,k) for i,j,k,d,op in path if op!='UNMATCHED_TEXT'}
    alternatives=[math.inf]*n
    for i in range(n,-1,-1):
        for j in range(m,-1,-1):
            for a,b,d,_ in edges(i,j):
                tail=d+back[a,b]
                if tail < back[i,j]:
                    back[i,j]=tail
                if a!=i and (j,b)!=chosen[i]:
                    alternatives[i]=min(alternatives[i],best[i,j]+tail)
    assert abs(best[n,m]-back[0,0])<1e-6
    scale['cost']=round(float(best[n,m]),5)
    for i,j,k,d,op in reversed(path):
        margin = alternatives[i]-best[n,m] if op!='UNMATCHED_TEXT' and math.isfinite(alternatives[i]) else 0.
        yield i,j,k,op,round(d,4),round(float(margin),4)
