"""Evidence and internal consistency are separate from semantic extraction."""
from __future__ import annotations

from ..semantic_card.layout import compact_literal

from collections import Counter,defaultdict
import re

from ..semantic_card.protocol import Ingredient
from .anchors import (amounts, absence, change, inside, intersects, issue, literal, obj,
                      pos, prepare, scan, string, uncertainty, unique_literals, warn)
from .assist import heading_aid, relationship_aid, role_contexts, suggest_gaps, zones
from .decode import active, arr, decode
from .groups import check_bindings, isolate_groups, validate_groups
from .intervals import index_cards
from .overlap import reconcile
from .protocol import Member
from .verification import scope_risk

STAGES = ('A4','A5','A6')


def track_errors(layout):
    """Find an explicitly reversed paired track without assuming all marginalia are notes."""
    groups = defaultdict(list)
    for b in layout.blocks:
        for sid,k,start,end,g in b['segments']:
            if g is not None and k in ('dual_left','dual_right'):
                groups[b['block_ref'],g].append((k,(b['offset']+start,b['offset']+end)))
    return [pt for group in groups.values() if len(group)==2 and group[0][0]=='dual_left'
            and group[1][0]=='dual_right' for k,pt in group]


def validate_entry(layout, card, single):
    f = obj(card['raw'])
    if (layout.ocr and scope_risk(layout,card['title']['pos'])
            and not layout.requires_review(card['title']['pos'])):
        # Restoring the spelling does not resolve where composition or
        # attributes belong. Keep this decision on the whole title.
        card['holds'].append('title_scope_requires_review')
    if not string(f.get('id')).strip() or len(f['id'])>32 or card['duplicate_id']:
        card['holds'].append('formula_id_missing_or_repeated')
    if not isinstance(f.get('rows'),list) or not isinstance(f.get('g',[]),list):
        card['holds'].append('invalid_formula_lists')
    if string(f.get('kind','entry')) not in ('entry','continuation'):
        card['holds'].append('mention_or_invalid_kind')
    if f.get('kind')=='continuation' and not string(f.get('pre')):
        card['warnings'].append('continuation_unlinked')
    count = Counter(string(r['id']) for r in card['rows'])
    for r in card['rows']:
        if not string(r['id']).strip() or count[string(r['id'])]!=1:
            issue(r,'composition','ingredient_id_missing_or_repeated')
        check = r['raw']
        if card.get('wire_schema')=='card-runs-1.0' and 'conflicting_value' in obj(check):
            check = dict(check)
            value = string(check.pop('conflicting_value'))
            citation = scan(layout,card['win'],check.get('d'),value,allow_space=True)
            if citation['pos'] and len(citation['whole'])==1 and not intersects(citation['pos'],pos(r,'h')):
                point = citation['pos']
                change(layout,card,r,'d',check.get('d'),layout.cite(point),pos(r,'d'),point,
                       'explicit_individual_value_in_quote',basis={'v':value,'whole':citation['whole']})
                r['fields']['d'] = scan(layout,card['win'],layout.cite(point))
            else:
                issue(r,'dose','value_not_in_individual_quote')
        try:
            (Member if single else Ingredient).model_validate(check)
        except (TypeError,ValueError) as exc:
            for err in getattr(exc,'errors',lambda:[])():
                key = (err.get('loc') or ['composition'])[0]
                field = key if key in ('d','p','c','op','h') else 'dose' if key=='conflicting_dose' else 'composition'
                issue(r,field,'invalid_field_type_or_key')
        if card['holds']:
            for reason in card['holds']:
                issue(r,'owner',reason)
    unique_literals(layout,card)
    validate_groups(layout,card,single)


def clean_overlap(layout,card,row):
    """Remove just a separately, literally quoted boundary. Never guess an inner cut."""
    p,d = pos(row,'p'),pos(row,'d')
    if not intersects(p,d):
        return
    if p!=d and (p[0]==d[0] or p[1]==d[1]):
        key,outer,inner = ('p',p,d) if inside(d,p) else ('d',d,p)
        q = (inner[1],outer[1]) if inner[0]==outer[0] else (outer[0],inner[0])
        if not row['group'] and q[0]<q[1] and ((key=='p' and amounts(layout).fullmatch(literal(layout,d))) or
                                              (key=='d' and amounts(layout).fullmatch(literal(layout,q)))):
            new = layout.cite(q)
            change(layout,card,row,key,row['fields'][key]['q'],new,outer,q,
                   'separate_boundary_already_quoted',meaning=True,
                   basis=dict(separate=inner,quote=layout.cite(inner)))
            row['fields'][key] = scan(layout,card['win'],new)
            return
    issue(row,'p','processing_dose_overlap')
    # A dose inside a longer processing clause is still separately locatable.
    if not (p!=d and inside(d,p) and amounts(layout).fullmatch(literal(layout,d))):
        issue(row,'d','processing_dose_overlap')


def structural(layout,c,r,reversed_tracks):
    t = c['title']['pos']
    h = pos(r,'h')
    raw = obj(r['raw'])
    if not t or not h:
        return
    scope = (t[1],c['limit'])
    if not inside(h,scope):
        issue(r,'owner','herb_outside_card')
    for key in ('p','d','c'):
        v = pos(r,key)
        if not v:
            continue
        if not inside(v,scope):
            issue(r,key,{'p':'processing','d':'dose','c':'condition'}[key]+'_outside_card')
        if intersects(v,h):
            issue(r,key,'overlap_with_herb')
        if any(intersects(v,q) for q in reversed_tracks):
            issue(r,key,'reversed_marginal_tracks')
    if any(intersects(h,q) for q in reversed_tracks):
        issue(r,'herb','reversed_marginal_tracks')
    clean_overlap(layout,c,r)
    d = pos(r,'d')
    if d and not r['group']:
        if d[0] < h[1]:
            issue(r,'dose','quantity_precedes_mention')
        if d[1] > r['next']:
            issue(r,'dose','quantity_crosses_member')
        if layout.raw[d[0]:d[0]+1] in ('各','俱','均'):
            issue(r,'dose','group_marker_without_members')
        if any(other is not r and intersects(pos(other,'h'),d) for other in c['rows']):
            issue(r,'dose','quantity_overlaps_other_herb')
    condition = pos(r,'c')
    if condition and condition[1] > h[0]:
        issue(r,'c','condition_order')
    op = string(raw.get('op'))
    if op and not condition:
        issue(r,'operation','operation_without_condition')
    if condition and not op:
        issue(r,'operation','unspecified_operation')
    if op not in ('','加'):
        issue(r,'op','non_additive_operation')
    if condition and op:
        section = layout.raw[condition[0]:h[0]]
        if op not in section:
            issue(r,'op','operation_marker_absent')
        elif op=='加':
            i = layout.raw.rfind(op,condition[0],h[0])
            r['operation_evidence'] = (i,i+1)
    uncertainty(layout,c,r)


def exact_fields(layout,card,row,stage):
    # Even the literal-only control needs a real operation character.
    if stage=='A4':
        op=string(obj(row['raw']).get('op'))
        h,c=pos(row,'h'),pos(row,'c')
        if op:
            index=layout.raw.rfind(op,c[0],h[0]) if h and c else -1
            if index<0:
                issue(row,'op','operation_marker_absent')
            else:
                row['operation_evidence']=(index,index+len(op))
    for k,e in row['fields'].items():
        if not e['pos']:
            issue(row,k,e['error'] or 'unlocated')
        elif literal(layout,e['pos'])!=e['value'] and not (
                k in ('d','p') and e.get('match_method')=='layout_whitespace'
                and compact_literal(literal(layout,e['pos'])) == compact_literal(e['value'])):
            issue(row,k,'not_verbatim')
        elif stage!='A4' and layout.requires_review(e['pos']):
            issue(row,k,'source_review')
    if layout.requires_review(card['title']['pos']):
        issue(row,'owner','title_source_review')
    if layout.ocr and scope_risk(layout,row.get('operation_evidence')):
        issue(row,'operation','operation_scope_requires_review')
    if (layout.ocr and scope_risk(layout,pos(row,'c'))
            and not layout.requires_review(pos(row,'c'))):
        issue(row,'condition','condition_scope_requires_review')
    if row['state']=='review':
        d = string(obj(row['raw']).get('d'))
        issue(row,'dose',{'!':'ocr_suspect','~':'region_missing','?':'model_undecided',
                          '':'not_specified'}.get(d,'unresolved_reference'))
    elif row['state']=='missing':
        reason = 'literal_cannot_prove_absence' if stage=='A4' else absence(layout,card,row)
        if reason:
            issue(row,'dose',reason)


def adjudicate(layout, responses, *, stage='A6', single=False, post=None):
    if stage not in STAGES:
        raise ValueError('unknown validation policy')
    cards = decode(layout,responses,'single' if single else 'D0')
    modern = layout.compiler_version == '2.0'
    if modern:
        intervals = index_cards(layout,cards,responses)
        if post is not None:
            post['formula_intervals'] = intervals
    else:
        prepare(layout,cards)
    if stage=='A6' and not modern:
        # T, not W. All grounded headings have already bounded each card in
        # prepare(). Keep mixed cards intact, including their context members.
        cards = [c for c in cards if active(layout,c)]
        heading_aid(layout,cards)
    reversed_tracks = track_errors(layout)
    for card in cards:
        if stage!='A4':
            validate_entry(layout,card,single)
        passages = zones(layout,card) if stage=='A6' else []
        if layout.compiler_version == '2.0':
            role_contexts(layout,card,passages)
        for r in card['rows']:
            if stage!='A4':
                structural(layout,card,r,reversed_tracks)
            exact_fields(layout,card,r,stage)
            if stage=='A6':
                relationship_aid(layout,card,r,passages)
        card['suggestions'] = suggest_gaps(layout,card) if stage=='A6' else []
    if modern:
        if post is not None:
            post['owner_candidates'],post['ownership_gaps'] = reconcile(layout,cards,responses,intervals)
        cards = [c for c in cards if active(layout,c)]
    if stage!='A4':
        check_bindings(cards)
        isolate_groups(cards)
    return cards
