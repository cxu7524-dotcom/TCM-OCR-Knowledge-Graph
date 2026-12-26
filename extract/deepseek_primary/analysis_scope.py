"""Optional post-freeze replay. No transport, no answer file, no production defaults.

T limits binding decisions to cards with target evidence.
W additionally ignores context-only titles as boundaries. It is diagnostic only.
P tests explicitly anchored indications immediately preceding the title.
U tests an alternative title boundary when the same reply also labels an exact
prefix as several effect atoms. It is a hypothesis, never publication authority.
"""
from __future__ import annotations

from copy import deepcopy
from collections import defaultdict
from .anchors import change, inside, intersects, literal, prepare, proof, scan
from .assist import FORM_SUFFIX, heading_aid, relationship_aid, suggest_gaps, zones
from .decode import active, decode, target
from .groups import check_bindings, isolate_groups
from .requests import check_windows
from .validate import exact_fields, structural, track_errors, validate_entry
from .projection import before_title, build, verified_attribute
from .verification import apply_regions
from ..semantic_card.layout import Layout

VERSION = 'scope-replay-1.0'


def distinct_cuts(layout, cards):
    """The overlap must be asserted, literal, exhaustive and unambiguous."""
    cuts = defaultdict(set)
    for c in cards:
        t = c['title']['pos']
        if not t or not c['rows'] or layout.requires_review(t) or c['duplicate_id']:
            continue
        for a in c['attrs']:
            if a['kind'] != '功效' or not verified_attribute(a):
                continue
            q = a['text']['pos']
            if (q[0] != t[0] or q[1] >= t[1] or layout.requires_review(q) or
                    not FORM_SUFFIX.fullmatch(literal(layout, (q[1],t[1])))):
                continue
            atoms = [v['pos'] for v in a['atoms']]
            if (len(atoms) >= 2 and all(atoms) and atoms[0][0] == q[0] and atoms[-1][1] == q[1]
                    and all(x[1] == y[0] for x,y in zip(atoms,atoms[1:]))):
                cuts[t].add(q)
    return {t:next(iter(v)) for t,v in cuts.items() if len(v)==1}


def split_overlap(layout, cards):
    cuts = distinct_cuts(layout,cards)
    # Repeated editorial ordering is evidence only on distinct title locations.
    if len({t[1] for t in cuts}) < 2:
        return
    for c in cards:
        t = c['title']['pos']
        if t not in cuts:
            continue
        q = cuts[t]
        new = (q[1],t[1])
        after = layout.cite(new)
        field = scan(layout,c['win'],after)
        if field['pos'] != new:
            continue
        change(layout,c,None,'t',c['title']['q'],after,t,new,
               'repeated_effect_title_overlap',meaning=True,
               basis=dict(prefix=proof(layout,q),other_locations=sorted(cuts),requires_review=True))
        c['title'] = field
        c['warnings'].append('experimental_title_boundary')
        if c['changes']:
            c['changes'][-1]['version'] = VERSION


def gate_attributes(layout,cards,allow):
    """Move the one-sided scope check here. All other projection gates remain active."""
    allowed = before_title(layout,cards) if allow else set()
    admitted = []
    for c in cards:
        t = c['title']['pos']
        if not t:
            continue
        for a in c['attrs']:
            q = a['text']['pos']
            for atom in a['atoms']:
                p = atom['pos']
                if inside(p,(t[1],c['limit'])):
                    continue
                if ((t,q,a['kind']) in allowed and inside(p,q) and not atom['error']
                        and not c['holds'] and not layout.requires_review(t)):
                    if target(layout,c['win'],atom):
                        admitted.append(dict(title=proof(layout,t),quote=proof(layout,q),
                            atom=proof(layout,p),kind=a['kind'],request_id=c['request'],
                            rule='explicit_repeated_preposed_attribute'))
                else:
                    atom['error'] = atom['error'] or a['text']['error'] or 'attribute_outside_card'
    return admitted


def replay_scope(item,responses,*,policy='TP',single=False):
    if set(policy)-set('TUPW') or len(policy)!=len(set(policy)) or ('W' in policy and 'T' not in policy):
        raise ValueError('unknown scope experiment')
    layout = Layout(item)
    apply_regions(layout,item)
    pairs = [(tuple(w) if w else (0,0,len(layout.blocks),len(layout.blocks)),deepcopy(v))
             for w,v in responses]
    check_windows(layout,[w for w,_ in pairs])
    clean = []
    for w,r in pairs:
        ok = r.get('usable',True) and r.get('status','ok') in ('ok','schema_error')
        clean.append((w,r if ok else dict(r,document=None)))
    raw_cards = decode(layout,clean,'single' if single else 'D0')
    if 'W' not in policy:
        prepare(layout,raw_cards)
    excluded = []
    cards = []
    for c in raw_cards:
        if 'T' in policy and not active(layout,c):
            excluded.append(dict(request_id=c['request'],formula=c['idx'],title=c['title']['q'],
                                 window=c['win'],reason='context_only_card'))
        else:
            cards.append(c)
    if 'W' in policy:
        prepare(layout,cards)
    heading_aid(layout,cards)
    if 'U' in policy:
        split_overlap(layout,cards)
    reversed_tracks = track_errors(layout)
    for c in cards:
        validate_entry(layout,c,single)
        passages = zones(layout,c)
        for r in c['rows']:
            structural(layout,c,r,reversed_tracks)
            exact_fields(layout,c,r,'A6')
            relationship_aid(layout,c,r,passages)
        c['suggestions'] = suggest_gaps(layout,c)
    check_bindings(cards)
    isolate_groups(cards)
    admissions = gate_attributes(layout,cards,True) if 'P' in policy else []
    # Projection uses its literal branch for attributes only, after the explicit
    # gate above. All row states, record derivation and graph checks are unchanged.
    doc = build(layout,cards,pairs,stage='A4' if 'P' in policy else 'A6',single=single)
    doc['strategy'] = 'A6-scope-'+(policy or 'control')
    doc['scope_experiment'] = dict(version=VERSION,policy=policy,excluded=excluded,admitted=admissions)
    doc['status'] = 'offline_diagnostic_only'
    doc['degraded'] = [dict(window=w,span=layout.bounds(w[1:3]),source='unresolved_window',
                            reason=r.get('status','unusable'),status='review')
                       for w,r in clean if r.get('document') is None]
    if layout.ocr:
        doc['image_review_required'] = True
        doc['unverified_regions'] = list(layout.uncertain_regions)
        doc['graph']['stats']['note'] = 'OCR 字流研究图，未经影像复核，不可作为确认知识发布'
    if doc['input_row_count'] != sum(r['target'] for c in raw_cards for r in c['rows']):
        raise RuntimeError('target changed')
    return doc
