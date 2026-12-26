"""Focal second-reading tickets derived exclusively from the current document."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from copy import deepcopy
from math import ceil

from ..semantic_card.layout import Layout
from ..semantic_card.protocol import fingerprint
from .anchors import AMOUNT,inside,literal,obj,pos,proof,string
from .validate import adjudicate


def classify(row,ocr):
    """Priorities are independent of book identity and correctness labels."""
    flags = set(row['issues']) | {why for key,why in row['holds']} | set(row['warnings'])
    out = set()
    if flags & {'invalid_group_id','duplicate_group_id','reverse_conflict','multiple_memberships',
                'mixed_dose_declarations','competing_dose_claim','missing_or_duplicate_member',
                'declared_member_count','conflicting_groups_at_position','group_member_ids',
                'group_nonmember_between','intervening_independent_dose','scope_order_conflict'}:
        out.add('membership')
    if any(x in s for s in flags for x in ('processing','amount_within','overlap')):
        out.add('processing')
    if flags & {'model_uncertain','same_amount_different_relations','negative_possible_shared',
                'intervening_amount','ambiguous','group_ambiguous','quantity_crosses_member',
                'possible_unlisted_scope','dose_after_administration','possible_serving_or_yield',
                'group_marker_without_members','negative_uncertain','model_undecided','not_specified',
                'unfamiliar_dose_form','group_source_review'}:
        out.add('amount')
    if any(x in s for s in flags for x in ('condition','addition','removal','operation')):
        out.add('condition')
    if any(x in s for s in flags for x in ('owner','outside_card','passage','unreported_heading','model_zone')):
        out.add('owner')
    if ocr and flags & {'source_review','source_marked_uncertain','model_reading_uncertain',
                       'ocr_suspect','source_gap','incomplete_dose_text','region_missing','ocr_not_observed'}:
        out.add('transcription')
    if any(e.get('error') for e in row['original_fields'].values()):
        out.add('citation')
    return sorted(out)


PRIORITY = dict(membership=10,owner=8,citation=7,condition=6,processing=6,omission=6,
                amount=5,transcription=4)


def tickets(item,pairs,*,single=False):
    layout = Layout(item)
    cards = adjudicate(layout,pairs,stage='A6',single=single)
    offsets = [b['offset'] for b in layout.blocks]
    def col(point):
        return bisect_right(offsets,point)-1
    offers = []
    for c in cards:
        t = c['title']['pos']
        if not t or c['holds'] or not any(r['target'] for r in c['rows']):
            continue
        risks = []
        for r in c['rows']:
            if not r['target'] or not pos(r,'h'):
                continue
            topics = classify(r,layout.ocr)
            if topics:
                risks.append(dict(row=r['idx'],h=pos(r,'h'),d=pos(r,'d'),topics=topics))
        extra = [s['position'] for s in c['suggestions'] if inside(
            s['position'],layout.bounds(c['win'][1:3]))]
        types = {k for entry in risks for k in entry['topics']}
        if extra:
            types.add('omission')
        if not types:
            continue
        # Add every potentially affected member, not unrelated rows.
        marked = {entry['row'] for entry in risks}
        for g in c.get('group_audit',[]):
            if marked.intersection(g['members']):
                for j in g['members']:
                    r=c['rows'][j]
                    if j not in marked and r['target'] and pos(r,'h'):
                        risks.append(dict(row=j,h=pos(r,'h'),topics=['member_check']))
                        marked.add(j)
        focus = [r['h'] for r in risks]+extra
        left = min([col(t[0])]+[col(q[0]) for q in focus])
        end = c['limit']
        if end<=t[1]:
            continue
        last = max([col(end-1)]+[col(q[1]-1) for q in focus])
        lo,hi = max(left-1,c['win'][0]),min(last+2,c['win'][3])
        # The reviewer receives original complete columns with immediate neighbors.
        if lo>left or last>=hi:
            continue
        score = max(PRIORITY[v] for v in types)
        offers.append(dict(item_id=layout.ident,request=c['request'],formula=c['idx'],title=t,
           window=c['win'],scope=(t[0],end),columns=(lo,left,last+1,hi),risks=risks,
           omissions=extra,topics=sorted(types),priority=score,
           affected=len(risks)+len(extra),source_hash=layout.text_hash))
    return offers


def select(offers,formula_count,*,ocr=False):
    # Bound workload by risk, with a fixed half-of-formulas cap and no score feedback.
    limit = min(10 if ocr else 5,ceil(formula_count/2))
    ranked = sorted(offers,key=lambda v:(-v['priority'],-v['affected'],v['item_id'],v['title'][0],v['request']))
    chosen = []
    for v in ranked:
        if len(chosen)==limit:
            break
        if any(z['item_id']==v['item_id'] and z['title']==v['title'] for z in chosen):
            continue
        chosen.append(v)
    return chosen


def local_item(item,ticket):
    layout = Layout(item)
    if ticket['source_hash']!=layout.text_hash:
        raise ValueError('input changed')
    lo,_,_,hi = ticket['columns']
    part = deepcopy(item['blocks'][lo:hi])
    offset = 0
    for block in part:
        block['offset'] = offset
        offset += len(block['text'])
    output = dict(id='rv'+fingerprint(ticket)[:18],blocks=part,
                  open_end=hi<len(layout.blocks) or layout.open_end)
    if layout.ocr:
        output['source_type']='ocr'
    assert Layout(output).raw==layout.raw[slice(*layout.bounds((lo,hi)))]
    return output


def question(item,ticket,*,choices=False):
    """A blind packet exposes only local column indices and issue categories.
    A choice packet adds literal, unranked source spans, never guessed OCR text.
    """
    layout = Layout(item)
    lo,left,right,hi = ticket['columns']
    offset = layout.bounds((lo,hi))[0]
    local = Layout(local_item(item,ticket))
    def local_point(pt):
        return pt[0]-offset,pt[1]-offset
    def label(pt):
        return local.alias[local.evidence(local_point(pt))[0].block_ref]
    focus = sorted({label(v['h']) for v in ticket['risks']}|{label(p) for p in ticket['omissions']},
                   key=lambda word:int(word[1:]))
    packet = dict(start='B'+str(left-lo+1),end='B'+str(right-lo),check_columns=focus,
                  questions=ticket['topics'])
    if choices:
        alternatives = set()
        start,end = ticket['scope']
        for v in ticket['risks']:
            ab = v['h']
            if inside(ab,(start,end)):
                alternatives.add(local.cite(local_point(ab)))
        for match in AMOUNT.finditer(layout.raw,start,end):
            alternatives.add(local.cite(local_point(match.span())))
            if match.start()>start and layout.raw[match.start()-1] in '各俱均':
                alternatives.add(local.cite(local_point((match.start()-1,match.end()))))
        amounts = [m.span() for m in AMOUNT.finditer(layout.raw,start,end)]
        bindings = []
        for entry in ticket['risks']:
            h = entry['h']
            if not inside(h,(start,end)):
                continue
            candidates = sorted(amounts,key=lambda p:abs(p[0]-h[1]))[:2]
            if inside(entry.get('d'),(start,end)):
                candidates.append(entry['d'])
            options = {local.cite(local_point(p)) for p in candidates}
            bindings.append(dict(h=local.cite(local_point(h)),d=sorted(options,key=fingerprint)))
        packet['alternatives']=sorted(alternatives,key=fingerprint)[:48]
        packet['bindings']=bindings[:20]
    return packet
