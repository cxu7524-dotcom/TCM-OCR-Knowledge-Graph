"""Review-only reconciliation of neighboring windows in the same sealed layout."""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import re

from ..semantic_card.protocol import fingerprint
from .anchors import inside, intersects, literal, obj, pos, proof
from .assist import END, PASSAGE, zones
from .decode import block
from .intervals import _POSSIBLE_TITLE


_ADMIN = re.compile(r'右作[一壹]服|上作[一壹]服|服法|用法|制法|煎服|加減|加减')
_OWNER_FIELDS = {'h','herb','owner','role','composition','condition','c','op','operation'}
_REVIEW = {'source_review','title_source_review'}


def _role_problem(card, row):
    raw = obj(row['raw'])
    return (card['holds'] or raw.get('op') or raw.get('c') or
            any(k in _OWNER_FIELDS and reason not in _REVIEW for k,reason in row['holds']) or
            'model_reading_uncertain' in row['warnings'])


def _potential_spans(layout, card, row):
    """An unresolved competing mention in the same block vetoes an automatic bridge."""
    anchor = row['fields']['h']
    if anchor['pos']:
        return [anchor['pos']]
    if anchor['hits']:
        return anchor['hits']
    i = block(anchor['q'])
    if i is not None and card['win'][0] <= i < card['win'][3]:
        return [layout.bounds((i,i+1))]
    return []


def reconcile(layout, cards, responses, intervals):
    """Only collect attribution suggestions; never splice rows or group declarations."""
    windows = [tuple(w) for w,_ in responses]
    replies = [r for _,r in responses]
    numbers = {w:i for i,w in enumerate(windows)}
    targets = [layout.bounds(w[1:3]) for w in windows]
    starts = [a for a,_ in targets]
    by_title = {tuple(f['title_range']):f for f in intervals}
    covered, claims = defaultdict(list), defaultdict(list)
    context, excluded = [], set()
    for c in cards:
        i = numbers[tuple(c['win'])]
        t = c['title']['pos']
        excluded.update(p for _,p in zones(layout,c))
        for r in c['rows']:
            h = pos(r,'h')
            if r['target']:
                covered[t,i].append(h)
            else:
                context.append((i,c,r))
            for span in _potential_spans(layout,c,r):
                j = bisect_right(starts,span[0])-1
                while j < len(targets) and targets[j][0]<span[1]:
                    claims[j].append((span,c,r))
                    j += 1

    def veto(i,c,r,t,h,j,entry):
        source = replies[i]
        if (source.get('status')!='ok' or not source.get('usable',True)
                or source.get('schema_ok') is False or not c['request']):
            return 'unreliable_source'
        if (entry['risks'] or obj(c['raw']).get('kind','entry') not in ('entry','continuation')
                or not inside(h,(entry['start'],entry['end']))):
            return 'unsafe_title'
        if abs(i-j)!=1 or not inside(h,targets[j]) or not inside(h,c['visible']):
            return 'outside_neighbor'
        if covered[t,j]:
            return 'partial_target'
        if _role_problem(c,r) or any(intersects(h,p) for p in excluded):
            return 'uncertain_role'
        if any(rx.search(layout.raw,entry['start'],h[0]) for rx in
               (END, PASSAGE, _ADMIN, _POSSIBLE_TITLE)):
            return 'passage_boundary'
        if any(x in literal(layout,h) for x in '#＃□■�?？'):
            return 'damaged_name'
        for p,other,claim in claims[j]:
            if claim is r or not intersects(p,h):
                continue
            if (p!=h or other['title']['pos']!=t or not pos(claim,'h')
                    or _role_problem(other,claim) or other is c):
                return 'competing_claim'
        return ''

    proposals, diagnostics = {}, {}
    for i,c,r in context:
        t, h = c['title']['pos'],pos(r,'h')
        entry = by_title.get(t)
        if not entry or obj(c['raw']).get('kind')=='mention':
            continue
        spans = _potential_spans(layout,c,r)
        if not spans:
            continue
        j = bisect_right(starts,spans[0][0])-1
        if h and h in covered[t,j]:
            continue
        source = dict(request_id=c['request'],window=c['win'],formula_index=c['idx'],
                      row_index=r['idx'],citation=r['fields']['h']['q'])
        target = dict(window=windows[j],request_id=replies[j].get('request_id'),
                      status=replies[j].get('status','unknown'),
                      intersection=[max(targets[j][0],entry['start']),min(targets[j][1],entry['end'])])
        reason = veto(i,c,r,t,h,j,entry) if h else 'unlocated_context'
        if reason:
            key = (t,j,reason)
            diagnostic = diagnostics.setdefault(key,dict(title_range=t,target=target,
                                                       reason=reason,sources=[]))
            diagnostic['sources'].append(source)
            continue
        key = (t,h)
        if key not in proposals:
            proposals[key] = dict(id='pending-owner-'+fingerprint([layout.text_hash,t,h])[:24],
                title_range=t,span=h,herb=literal(layout,h),field='owner',status='pending',
                reason='uncovered_target',target=target,sources=[],evidence=proof(layout,h),
                text_verified=False,semantic_verified=False,publish_approved=False)
        proposals[key]['sources'].append(source)
    return [proposals[k] for k in sorted(proposals)], list(diagnostics.values())
