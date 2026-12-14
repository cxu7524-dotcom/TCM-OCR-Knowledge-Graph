"""Deterministic physical-column proposals in deskewed half-page coordinates."""
from __future__ import annotations

import cv2
import numpy as np


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _period_grid(ink, clean, frame, boundaries, rules, detections, groups, level):
    """Fit one phase and pitch; each predicted node receives at most one vote."""
    x0, y0, x1, y1 = frame
    height, width = y1-y0, x1-x0
    lo, hi = .045*height, .135*height
    if hi >= width or lo < 2:
        return None
    lines = np.asarray(boundaries, dtype=float)
    # Density at the paper edge should not decide the phase or pitch.
    interior = lines[(lines >= x0+.06*width) & (lines <= x1-.06*width)]
    # Main lines are independent evidence; notes and advertisements are not.
    # Repeated short boxes can also establish a text row at the same x.
    dets = []
    if level >= 3:
        for d in detections or []:
            box = d.get('box')
            kind = str(d.get('class_name', ''))
            if not box or not d.get('kept', True) or kind in ('line_note', 'line_ad', 'ad'):
                continue
            a, b = float(box[0]), float(box[2])
            if b > a:
                dets.append(((a+b)/2, b-a, float(box[3])-float(box[1]), kind))
    gs = []
    for g in groups or []:
        box, left, right = g.get('group_bbox'), g.get('left_bbox'), g.get('right_bbox')
        if box and left and right and box[2] > box[0]:
            a, b = float(box[0]), float(box[2])
            main = g.get('main_bbox')
            gs.append(((a+b)/2, b-a, bool(main and main[0] < (a+b)/2 < main[2])))
    # Cluster repeated detections and vertically repeated groups at the same x.
    def unique(values, tolerance):
        result = []
        for v in sorted(values):
            if result and v-result[-1][-1] <= tolerance:
                result[-1].append(v)
            else:
                result.append([v])
        return np.array([np.mean(v) for v in result])
    dets.sort()
    clusters = []
    for d in dets:
        if clusters and d[0]-clusters[-1][-1][0] <= .12*lo:
            clusters[-1].append(d)
        else:
            clusters.append([d])
    eligible = [c for c in clusters if len(c) >= 2 or
                any(d[2] >= .3*height and d[3] == 'line_main' for d in c)]
    widths = [np.median([d[1] for d in c]) for c in eligible]
    typical = float(np.median(widths)) if widths else 0.
    centers = np.array([np.median([d[0] for d in c]) for c, w in zip(eligible, widths)
                        if .55*typical <= w <= 1.8*typical and
                        x0+.04*width <= np.median([d[0] for d in c]) <= x1-.04*width])
    # Only suppress repeated center hits when independent main boxes establish
    # a regular, single-track row sequence. Keep the original rule evidence.
    excluded = []
    if level >= 3:
        boxes = [d['box'] for d in detections or [] if d.get('kept', True)
                 and d.get('class_name') == 'line_main' and d.get('box')
                 and d['box'][2] > d['box'][0] and d['box'][3]-d['box'][1] >= .12*height]
        boxes.sort(key=lambda b: (b[0]+b[2])/2)
        distinct = []
        for b in boxes:
            if not distinct or (b[0]+b[2]-distinct[-1][0]-distinct[-1][2])/2 > .12*lo:
                distinct.append(b)
        gaps = np.diff([(b[0]+b[2])/2 for b in distinct])
        spacing = float(np.median(gaps)) if len(gaps) else 0.
        regular = (len(distinct) >= 5 and lo <= spacing <= hi and
                   sum(abs(g-spacing) <= .2*spacing for g in gaps) >= 4 and
                   np.median([b[2]-b[0] for b in distinct]) <= .8*spacing)
        # A sustained measured ruling sequence is stronger counter-evidence.
        ruled = sum(abs(g-spacing) <= .14*spacing for g in np.diff(lines)) >= 4 if spacing else False
        if regular and not ruled:
            for x in interior:
                matches = [r for r in rules or [] if abs(float(r['x'])-x) <= .12*lo and
                           any(abs(float(r['x'])-(b[0]+b[2])/2) <= .35*(b[2]-b[0]) and
                               max(0., min(float(r['y1']), b[3])-max(float(r['y0']), b[1])) >=
                               .5*(b[3]-b[1]) for b in distinct)]
                if matches:
                    excluded.append({'boundary': float(x), 'rules': [dict(r) for r in matches]})
            if len(excluded) >= 2:
                rejected = {e['boundary'] for e in excluded}
                lines = np.array([x for x in lines if x not in rejected])
                interior = np.array([x for x in interior if x not in rejected])
            else:
                excluded = []
    # Keep long main detections independent of the group-based evidence below.
    mains = [d for d in dets if d[3] == 'line_main' and d[2] >= .5*height]
    gc = unique([g[0] for g in gs], .06*lo)
    upper = clean[:len(clean)//2].sum(axis=0).astype(float)
    lower = clean[len(clean)//2:].sum(axis=0).astype(float)
    profile = np.minimum(upper, lower)
    if profile.max(initial=0):
        profile /= profile.max()
    def ink_at(xs):
        indices = np.clip(np.rint(xs-x0).astype(int), 0, len(profile)-1)
        return profile[indices]
    best = None
    candidates = []
    for pitch in np.arange(lo, hi+0.25, max(.5, height/1200)):
        shift = int(round(pitch))
        norm = np.linalg.norm(profile[:-shift])*np.linalg.norm(profile[shift:])
        autocorr = float(np.dot(profile[:-shift], profile[shift:])/norm) if norm else 0.
        # A center implies a boundary half a pitch away.
        anchors = list(interior) + list(centers-pitch/2) + list(gc-pitch/2)
        if not anchors:
            continue
        phases = unique([v % pitch for v in anchors], .04*pitch)
        for phase in phases:
            start = int(np.ceil((x0-phase)/pitch))
            stop = int(np.floor((x1-phase)/pitch))
            nodes = phase + np.arange(start, stop+1)*pitch
            if len(nodes) < 4:
                continue
            mid = (nodes[:-1]+nodes[1:])/2
            def nearest(points, targets):
                if not len(points):
                    return np.full(len(targets), np.inf)
                return np.min(np.abs(targets[:, None]-points[None, :]), axis=1)
            residual = nearest(interior, nodes)/pitch
            hit = residual <= .14
            center_hit = nearest(centers, mid) <= .18*pitch
            group_hit = np.array([any(abs(c-m) <= .18*pitch and abs(w-pitch) <= .3*pitch
                                      for c, w, cross in gs) for m in mid])
            cross_hit = np.array([any(cross and abs(c-m) <= .18*pitch and abs(w-pitch) <= .3*pitch
                                      for c, w, cross in gs) for m in mid])
            # Count both explained observations and supported cells. This makes
            # skipping alternate main rows as costly as inventing empty cells.
            evidence = centers
            if cross_hit.sum() >= 2 and hit.sum() >= 3:
                paired = np.array([c for c, w, cross in gs if cross and
                                   abs(w-pitch) <= .3*pitch])
                evidence = unique(paired, .06*lo)
            matched = int((nearest(mid, evidence) <= .18*pitch).sum())
            occupied = int((nearest(evidence, mid) <= .18*pitch).sum())
            consensus = 2*min(matched, occupied)/max(1, len(evidence)+len(mid))
            direct = int(np.sum(np.abs(np.diff(evidence)-pitch) <= .2*pitch))
            reliable = len(evidence) >= 3 and matched >= .6*len(evidence) and direct >= 2
            center_error = float(np.mean(np.minimum(nearest(mid, evidence)/pitch, .2))) if len(evidence) else 0.
            # Distinct occupied grid locations, not raw line or detection counts.
            n = int(hit.sum())
            adjacent = int((hit[:-1] & hit[1:]).sum())
            cn, gn = int(center_hit.sum()), int(group_hit.sum())
            center_adjacent = int((center_hit[:-1] & center_hit[1:]).sum())
            group_adjacent = int((group_hit[:-1] & group_hit[1:]).sum())
            if not (n >= 3 and adjacent >= 2 or cn >= 3 and center_adjacent >= 2 or
                    gn >= 3 and group_adjacent >= 2):
                continue
            coverage = n/len(nodes)
            line_matched = int((nearest(nodes, interior) <= .14*pitch).sum())
            line_consensus = 2*min(n, line_matched)/max(1, len(nodes)+len(interior))
            support = max(coverage, cn/max(1, len(mid)), gn/max(1, len(mid)))
            if support < .35:
                continue
            contrast = float(np.mean(ink_at(mid))-np.mean(ink_at(nodes)))
            error = float(np.mean(np.minimum(residual, .2)))
            # A run of full-width long main rows is independent evidence for
            # the pitch, even when crossing groups replace the general centers.
            main_centers = unique([x for x, w, length, kind in mains
                                   if .75*pitch <= w <= 1.35*pitch], .06*lo)
            main_hit = nearest(main_centers, mid) <= .18*pitch
            main_chain = max((b-a for a, b in _runs(main_hit)), default=0)
            if main_chain < 5:
                main_chain = 0
            # Density-independent rewards and a penalty for unsupported nodes
            # prevent an additional half-period node from being free.
            score = (2.5*coverage + 1.2*adjacent/max(1, len(mid)) +
                     1.5*cn/max(1, len(mid)) + 1.5*gn/max(1, len(mid)) +
                     .7*int(cross_hit.sum())/max(1, len(mid)) + .55*contrast +
                     1.5*autocorr - error + 5*line_consensus +
                     (4*consensus - 4*center_error if reliable else 0) +
                     10*main_chain/max(1, len(mid)))
            entry = dict(period=float(pitch), phase=float(phase), score=float(score),
                         line_support=n, adjacent_support=adjacent, center_support=cn,
                         group_support=gn, coverage=float(support), residual=error,
                         ink_contrast=contrast, ink_autocorrelation=autocorr)
            if best is None or score > best[0]:
                best = (score, pitch, phase, nodes, hit, center_hit, group_hit, entry)
    if best is None:
        return None
    _, pitch, phase, nodes, hit, center_hit, group_hit, entry = best
    candidates.append(dict(entry))
    # Include bounded blank cells between supported cells. Outside the supported
    # run, require content or two measured boundaries; never extend half a cell.
    all_dist = np.min(np.abs(nodes[:, None]-lines[None, :]), axis=1) if len(lines) else np.full(len(nodes), np.inf)
    observed = all_dist <= .14*pitch
    mids = (nodes[:-1]+nodes[1:])/2
    content = center_hit | group_hit | (ink_at(mids) > .08)
    cell = content | (observed[:-1] & observed[1:])
    indices = np.flatnonzero(cell)
    if len(indices) < 2:
        return None
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 3)+1)
    run = max(runs, key=lambda r: (len(r), r[-1]-r[0]))
    if len(run) < 2:
        return None
    first, last = int(run[0]), int(run[-1])
    # Snap to one nearest actual line, only when it is close to its node.
    snapped = nodes.copy()
    inferred = []
    for i in range(first, last+2):
        if observed[i]:
            snapped[i] = lines[np.argmin(np.abs(lines-nodes[i]))]
        else:
            inferred.append(float(nodes[i]))
    intervals = [(float(snapped[i]), float(snapped[i+1]), 'period_grid')
                 for i in range(first, last+1)]
    model = {'candidates': candidates, 'selected_period': float(pitch), 'phase': float(phase),
             'reason': 'period_grid', 'confidence': entry}
    if excluded:
        model['excluded_text_center_rules'] = excluded
    return intervals, inferred, model


def _audit_outer(intervals, frame, image_width, gray, boundaries, detections, groups, pitch, side):
    """Review only the physical outside end of a well-supported fitted grid."""
    x0, y0, x1, y1 = frame
    height = y1-y0
    offset = (x0+x1)/2-image_width/2
    if len(intervals) < 5 or side == 'single':
        return intervals, []
    if side is None:
        if abs(offset) < .05*(x1-x0):
            return intervals, []
        outer = 0 if offset < 0 else -1
    elif side in ('left', 'right'):
        outer = 0 if side == 'left' else -1
    else:
        return intervals, []
    mains = []
    for d in detections or []:
        box = d.get('box')
        if (box and d.get('kept', True) and d.get('class_name') == 'line_main'
                and box[2] > box[0] and box[3] > box[1]):
            mains.append(((float(box[0])+float(box[2]))/2,
                          float(box[2])-float(box[0]), float(box[3])-float(box[1])))
    # Long rows establish a scale for the original text-based review.
    long = [d for d in mains if d[2] >= .3*height]
    typical_width = float(np.median([d[1] for d in long])) if long else 0.
    typical_length = float(np.median([d[2] for d in long])) if long else 0.
    def normal(cell):
        a, b, _ = cell
        mid = (a+b)/2
        return any(abs(x-mid) <= .2*pitch and .65*typical_width <= width <= 1.6*typical_width
                   and length >= .25*typical_length for x, width, length in mains)
    ordered = intervals if outer == 0 else intervals[::-1]
    a, b, _ = ordered[0]
    distance = a-x0 if outer == 0 else x1-b
    if (normal(ordered[0]) or
            (distance > .35*pitch and not (side in ('left', 'right') and distance < pitch))):
        return intervals, []
    for g in groups or []:
        box, left, right = g.get('group_bbox'), g.get('left_bbox'), g.get('right_bbox')
        if (box and left and right and a <= (box[0]+box[2])/2 <= b
                and abs((box[2]-box[0])-pitch) <= .3*pitch
                and left[2] <= right[0] and right[0]-left[2] >= .08*pitch):
            return intervals, []
    matched = [d for d in (detections or []) if d.get('box') and d.get('kept', True)
               and a <= (float(d['box'][0])+float(d['box'][2]))/2 < b]
    # Measured ruling lines at the cell boundaries are not a black paper band.
    # Otsu is relative to the paper color; a uniform crop contains no ink.
    if gray.min() == gray.max():
        ink = np.zeros(gray.shape, dtype=np.uint8)
    else:
        threshold, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        ink = (gray <= threshold).astype(np.uint8)
    strip = ink[:, max(0, int(np.ceil(a+.15*pitch-x0))):
                   min(ink.shape[1], int(np.floor(b-.15*pitch-x0)))]
    coverage = strip.mean(axis=0) if strip.size else np.array([])
    broad_black = max((end-start for start, end in _runs(coverage >= .6)), default=0) >= .25*(b-a)
    black_edge = bool(coverage.size and np.max(coverage) >= .8)
    if broad_black:
        kept = intervals[1:] if outer == 0 else intervals[:-1]
        return kept, [{'bbox': [float(a), y0, float(b), y1], 'reason': 'broad_black_edge'}]
    if distance > .35*pitch:
        return intervals, []
    if (len(long) < 4 or sum(normal(c) for c in intervals) < 4
            or not all(normal(c) for c in ordered[1:4])):
        return intervals, []
    bounded = all(any(abs(x-v) <= .14*pitch for x in boundaries) for v in (a, b))
    if black_edge:
        reason = 'black_edge'
    elif matched and all(float(d['box'][2])-float(d['box'][0]) < .6*typical_width
                         or float(d['box'][3])-float(d['box'][1]) < .25*typical_length
                         or d.get('class_name') in ('line_note', 'line_ad', 'ad')
                         for d in matched):
        reason = 'narrow_or_short_text'
    elif not matched and not bounded:
        reason = 'unsupported_outer_cell'
    else:
        return intervals, []
    kept = intervals[1:] if outer == 0 else intervals[:-1]
    return kept, [{'bbox': [float(a), y0, float(b), y1], 'reason': reason}]


def recover_columns(image, frame, rules, detections, groups, mode, side=None):
    """Recover columns using only evidence available at the requested stage.

    ``frame`` and all input boxes are xyxy in the supplied image's coordinates.
    A seam is the center of a physical column, not an inferred page gutter.
    """
    levels = {'half': 0, 'deskew': 0, 'rules': 1, 'scale': 2, 'deim': 3}
    if mode not in levels:
        raise ValueError('unknown mode')
    level = levels[mode]
    h, w = image.shape[:2]
    x0, y0, x1, y1 = map(float, frame)
    x0, y0, x1, y1 = max(0., x0), max(0., y0), min(float(w), x1), min(float(h), y1)
    if x1 <= x0 or y1 <= y0:
        return {'columns': [], 'evidence': {'mode': mode}}
    ix0, iy0, ix1, iy1 = int(np.floor(x0)), int(np.floor(y0)), int(np.ceil(x1)), int(np.ceil(y1))
    gray = cv2.cvtColor(image[iy0:iy1, ix0:ix1], cv2.COLOR_BGR2GRAY)
    ink = (gray < 200).astype(np.uint8)
    # Remove persistent vertical strokes, including frame and ruling ink.
    length = max(3, int((y1-y0) * .35))
    lines = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((length, 1), np.uint8))
    clean = ink & (1-lines)
    profile = clean.sum(axis=0)
    threshold = max(2., float(profile.max()) * .12) if profile.size else 2.
    spans = []
    for a, b in _runs(profile >= threshold):
        rows = np.flatnonzero(clean[:, a:b].sum(axis=1))
        if rows.size and rows[-1]-rows[0]+1 >= .12*(y1-y0):
            spans.append([float(ix0+a), float(ix0+b), float(iy0+rows[0]), float(iy0+rows[-1]+1)])

    boundaries = []
    if level >= 1:
        for r in rules or []:
            x = float(r['x'])
            overlap = max(0., min(y1, float(r['y1'])) - max(y0, float(r['y0'])))
            if x0 <= x <= x1 and overlap >= .3*(y1-y0) and float(r['strength']) > 0:
                boundaries.append(x)
        boundaries.sort()
        # Adjacent lines much closer than the typical spacing form one boundary.
        if len(boundaries) >= 3:
            gaps = np.diff(boundaries)
            normal = float(np.median(gaps))
            merged = [boundaries[0]]
            for x in boundaries[1:]:
                if x-merged[-1] < .25*normal:
                    merged[-1] = (merged[-1]+x)/2
                else:
                    merged.append(x)
            boundaries = merged

    inferred = []
    model = {'candidates': [], 'selected_period': None, 'phase': None,
             'reason': 'earlier_stage' if level < 2 else 'insufficient_support'}
    intervals = []
    fitted = (_period_grid(ink, clean, (x0, y0, x1, y1), boundaries, rules,
                           detections, groups, level) if level >= 2 else None)
    if fitted:
        intervals, inferred, model = fitted
        if level >= 3:
            intervals, excluded = _audit_outer(intervals, (x0, y0, x1, y1), w,
                                                gray, boundaries, detections, groups,
                                                model['selected_period'], side)
            model['excluded_outer_cells'] = excluded
    elif level >= 2 and len(boundaries) > 7:
        intervals = ([(a, b, 'rules') for a, b in zip(boundaries[:-1], boundaries[1:])]
                     if len(boundaries) >= 2 else [(a, b, 'ink') for a, b, _, _ in spans])
    elif level >= 2:
        # Candidate periods come from observed rules and independent group/box
        # geometry. Multiples allow several consecutive missing rules.
        gs = []
        for g in groups or []:
            box, right, left = g.get('group_bbox'), g.get('right_bbox'), g.get('left_bbox')
            if not (box and right and left):
                continue
            a, b = float(box[0]), float(box[2])
            if b <= a:
                continue
            main = g.get('main_bbox')
            cross = bool(main and float(main[0]) < (a+b)/2 < float(main[2]))
            track_width = max(float(right[2])-float(right[0]), float(left[2])-float(left[0]))
            gs.append((a, b, (a+b)/2, cross, track_width))
        gs.sort(key=lambda g: g[2])
        ds = []
        if level >= 3:
            for d in detections or []:
                box = d.get('box')
                if box and d.get('kept', True) and float(box[2]) > float(box[0]):
                    ds.append(((float(box[0])+float(box[2]))/2,
                               float(box[2])-float(box[0]), str(d.get('class_name', ''))))
        ds.sort()
        raw = []
        for step in (1, 2):
            raw.extend((boundaries[i+step]-boundaries[i])/div
                       for i in range(len(boundaries)-step) for div in (1, 2, 3)
                       if boundaries[i+step] > boundaries[i])
        raw.extend(g[1]-g[0] for g in gs)
        raw.extend(gs[i+1][2]-gs[i][2] for i in range(len(gs)-1))
        raw.extend((ds[i+1][0]-ds[i][0])*factor for i in range(len(ds)-1) for factor in (1, 2))
        raw = sorted(v for v in raw if v >= 4 and v <= x1-x0)
        candidates = []
        for p in raw:
            if candidates and abs(p-candidates[-1]) < .08*candidates[-1]:
                continue
            candidates.append(p)
        for p in candidates:
            gaps = np.diff(boundaries)
            direct = sum(abs(g-p) <= .16*p for g in gaps)
            multiples = sum(1 for g in gaps if 1 <= round(g/p) <= 4 and
                            abs(g/p-round(g/p)) <= .16)
            # Alignment to a common phase rejects repeated unrelated distances.
            phases = [sum(abs((x-y)/p-round((x-y)/p)) <= .16 for x in boundaries)
                      for y in boundaries]
            line_phase = max(phases, default=0)
            anchor = boundaries[int(np.argmax(phases))] if phases else x0
            strong_phase = sum(float(r['strength']) for r in (rules or [])
                if x0 <= float(r['x']) <= x1 and
                abs((float(r['x'])-anchor)/p-round((float(r['x'])-anchor)/p)) <= .16)
            upper = clean[:clean.shape[0]//2].sum(axis=0)
            lower = clean[clean.shape[0]//2:].sum(axis=0)
            aligned_ink = sum(1 for i in range(len(upper)) if upper[i] and lower[i] and
                abs(((ix0+i-anchor)/p)-round((ix0+i-anchor)/p)-.5) <= .2)
            group_width = sum(abs((g[1]-g[0])-p) <= .3*p for g in gs)
            group_gap = sum(abs((b[2]-a[2])-p) <= .2*p for a, b in zip(gs[:-1], gs[1:]))
            cross = sum(g[3] and abs((g[1]-g[0])-p) <= .3*p for g in gs)
            det_gap = sum(abs((b[0]-a[0])-p) <= .18*p for a, b in zip(ds[:-1], ds[1:]))
            det_half = sum(abs(2*(b[0]-a[0])-p) <= .18*p and
                           (not a[2] or not b[2] or a[2] == b[2]) and
                           min(a[1], b[1]) >= .5*max(a[1], b[1])
                           for a, b in zip(ds[:-1], ds[1:]))
            candidates_entry = {'period': float(p), 'line_direct': int(direct),
                'line_multiples': int(multiples), 'line_phase': int(line_phase),
                'strong_line_phase': float(strong_phase), 'aligned_ink': int(aligned_ink),
                'group_width': int(group_width), 'group_gap': int(group_gap),
                'cross_main': int(cross), 'detection_gap': int(det_gap),
                'detection_half_gap': int(det_half)}
            model['candidates'].append(candidates_entry)
        # Repeated measured full gaps outweigh harmonics and text centers.
        viable = [c for c in model['candidates'] if c['line_direct'] >= 2 and c['line_phase'] >= 3]
        chosen = max(viable, key=lambda c: (c['line_direct'], c['strong_line_phase'], c['line_phase'],
                     c['line_multiples'], c['aligned_ink'], c['period']), default=None)
        if chosen:
            pitch = chosen['period']
            anchor = max(boundaries, key=lambda y: sum(abs((x-y)/pitch-round((x-y)/pitch)) <= .16 for x in boundaries))
            model.update(selected_period=pitch, phase=float(anchor % pitch), reason='repeated_rules')
            # Only fill gaps consistent with an integer number of periods.
            for a, b in zip(boundaries[:-1], boundaries[1:]):
                n = int(round((b-a)/pitch))
                if 2 <= n <= 4 and abs((b-a)/pitch-n) <= .18:
                    inferred.extend(a+(b-a)*i/n for i in range(1, n))
            boundaries = sorted(boundaries + inferred)
            intervals = [(a, b, 'rules') for a, b in zip(boundaries[:-1], boundaries[1:])]
            # Drop narrow outer cells when the rest follows a reliable period.
            while len(intervals) > 1 and intervals[0][1]-intervals[0][0] < .45*pitch:
                intervals.pop(0)
            while len(intervals) > 1 and intervals[-1][1]-intervals[-1][0] < .45*pitch:
                intervals.pop()
            if intervals:
                a, b = intervals[0][0], intervals[-1][1]
                if .55*pitch <= a-x0 <= 1.25*pitch:
                    intervals.insert(0, (x0, a, 'frame'))
                if .55*pitch <= x1-b <= 1.25*pitch:
                    intervals.append((b, x1, 'frame'))
        elif len(boundaries) >= 2:
            intervals = [(a, b, 'rules') for a, b in zip(boundaries[:-1], boundaries[1:])]
        else:
            intervals = [(a, b, 'ink') for a, b, _, _ in spans]
            # Repeated compact paired tracks support merging; a lone dubious
            # group cannot consume a neighboring large character column.
            supported = [g for g in gs if g[4] <= .4*(g[1]-g[0])]
            if len(supported) >= 2:
                for ga, gb, center, cross, tw in supported:
                    hits = [i for i, (a, b, _) in enumerate(intervals)
                            if ga <= (a+b)/2 <= gb and b-a <= .45*(gb-ga)]
                    if len(hits) >= 2 and hits == list(range(hits[0], hits[-1]+1)):
                        first, last = hits[0], hits[-1]
                        intervals[first:last+1] = [(intervals[first][0], intervals[last][1], 'group')]
                model['reason'] = 'repeated_paired_groups'
        # Cross-seam main characters plus repeated group geometry and DEIM
        # half-spacing can establish full physical columns without rules.
        two = [c for c in model['candidates'] if c['cross_main'] >= 2 and
               c['group_width'] >= 2 and c['group_gap'] >= 1 and
               c['detection_half_gap'] >= 2] if level >= 3 else []
        if two and not chosen:
            chosen = max(two, key=lambda c: (c['cross_main'], c['group_gap'],
                         c['detection_half_gap'], -c['period']))
            pitch = chosen['period']
            centers = [g[2] for g in gs if abs(g[1]-g[0]-pitch) <= .3*pitch and g[3]]
            intervals = [(max(x0, c-pitch/2), min(x1, c+pitch/2), 'group_period') for c in centers]
            model.update(selected_period=pitch, phase=float(centers[0] % pitch),
                         reason='groups_cross_main_detection_half_spacing')

    elif len(boundaries) >= 2:
        intervals = [(a, b, 'rules') for a, b in zip(boundaries[:-1], boundaries[1:])]
    else:
        intervals = [(a, b, 'ink') for a, b, _, _ in spans]

    columns = []
    for a, b, source in intervals:
        if b <= a:
            continue
        hits = [s for s in spans if min(b, s[1])-max(a, s[0]) > 0]
        evidence = {'source': source, 'ink': bool(hits),
                    'inferred_boundary': any(abs(v-a) < 1e-6 or abs(v-b) < 1e-6 for v in inferred)}
        if level >= 2:
            evidence['group_support'] = sum(1 for g in (groups or []) if g.get('group_bbox') and
                a <= (float(g['group_bbox'][0])+float(g['group_bbox'][2]))/2 <= b)
            evidence['cross_seam_main'] = sum(1 for g in (groups or []) if g.get('main_bbox') and
                float(g['main_bbox'][0]) < (a+b)/2 < float(g['main_bbox'][2]))
        if level >= 3:
            matched = [d for d in (detections or []) if d.get('box') and
                       a <= (float(d['box'][0])+float(d['box'][2]))/2 < b]
            centers = sorted((float(d['box'][0])+float(d['box'][2]))/2 for d in matched)
            evidence['detections'] = len(matched)
            evidence['detection_classes'] = sorted({str(d.get('class_name', '')) for d in matched})
            evidence['detection_center_gaps'] = [float(v-u) for u, v in zip(centers[:-1], centers[1:])]
            evidence['detection_widths'] = [float(d['box'][2])-float(d['box'][0]) for d in matched]
        uncertainty = []
        if level >= 2 and model['selected_period'] is None:
            uncertainty.append('period_unconfirmed')
        if not hits:
            uncertainty.append('empty')
        if source == 'frame' or evidence['inferred_boundary']:
            uncertainty.append('inferred_boundary')
        columns.append({'bbox': [float(a), y0, float(b), y1], 'center': float((a+b)/2),
                        'width': float(b-a), 'seam': float((a+b)/2),
                        'evidence': evidence, 'uncertainty': uncertainty})
    columns.sort(key=lambda c: -c['center'])
    return {'columns': columns, 'evidence': {'mode': mode, 'projection_count': len(spans),
            'rule_count': len(boundaries) if fitted else len(boundaries)-len(inferred), 'inferred_rule_count': len(inferred),
            'period_model': model}}




