"""After extraction, constrain literal choices to the observed physical title instance.

The index cannot create an entry. Unreliable titles can stop a search, but cannot
authorize an assignment. A request never gets evidence outside its own view.
"""
from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
import re

from .anchors import change, initialize, inside, intersects, literal, neighbors, obj, pos
from .assist import heading_aid, zones
from .decode import block, scan, string, target
from .title_review import protect_titles, title_risks


_POSSIBLE_TITLE = re.compile(r'(?:又|另)[一壹]?方|附方|次方|方[名曰]')


def _source(layout, card, replies):
    return dict(request_id=card['request'], window=card['win'], index=card['idx'],
                kind=obj(card['raw']).get('kind','entry'), target=target(layout,card['win'],card['title']),
                status=replies[card['win']].get('status','ok'))


def _index(layout, cards, replies, risks):
    sources, ambiguous, mentions = defaultdict(list), set(), set()
    unreliable = set()
    prior_entries = {}
    for c in cards:
        w = c['win']
        c['visible'] = layout.bounds((w[0],w[3]))
        title, t = c['title'],c['title']['pos']
        if obj(c['raw']).get('kind') == 'mention':
            if t:
                mentions.add(t)
        elif t:
            source = _source(layout,c,replies)
            raw = obj(c['raw'])
            if source['kind'] == 'continuation':
                # Card identifiers are only meaningful in the same response.
                # A cross-window continuation must cite the very same heading.
                pre = string(raw.get('pre')).strip()
                if not pre or (prior_entries.get((w,pre)) != t and scan(layout,w,pre)['pos'] != t):
                    c['holds'].append('continuation_unlinked')
                    source['unlinked'] = True
            elif source['kind'] == 'entry' and not c['duplicate_id']:
                prior_entries[w,string(raw.get('id'))] = t
            sources[t].append(source)
        elif title['hits']:
            ambiguous.update(title['hits'])
        else:
            # Missing or malformed title references do not turn a blind span
            # into another formula's material.
            index = block(title['q'])
            if index is not None and w[0] <= index < w[3]:
                unreliable.add(layout.bounds((index,index+1)))
            else:
                unreliable.add(layout.bounds(w[1:3]))
    titles = sorted(sources)
    stops = sorted({p[0] for p in titles} | {p[0] for p in ambiguous | unreliable})
    index = {}
    for i,t in enumerate(titles):
        following = bisect_right(stops,t[0])
        end = stops[following] if following<len(stops) else len(layout.raw)
        risk = risks.get(t, {})
        flags = list(risk['signals']) if risk.get('high') else []
        src = sources[t]
        if not any(s['target'] and s['kind']=='entry' for s in src):
            flags.append('context_only')
        if not any(s['kind']=='entry' for s in src):
            flags.append('unlinked_continuation')
        if t in mentions or any(s['kind'] not in ('entry','continuation') for s in src):
            flags.append('title_role_conflict')
        if (end<t[1] or (i and titles[i-1][1]>t[0]) or
                (i+1<len(titles) and titles[i+1][0]<t[1])):
            flags.append('overlapping_titles')
        if any(intersects(t,u) for u in ambiguous | unreliable):
            flags.append('unresolved_title')
        index[t] = dict(title=literal(layout,t), title_range=t, start=t[1], end=max(t[1],end),
                        open_end=layout.open_end and end==len(layout.raw),
                        risks=flags, sources=src)
    # A suspect heading may stop a search. It must not, on its own, turn
    # several plausible occurrences into one apparently certain assignment.
    untrusted = {p[0] for p in ambiguous | unreliable}
    untrusted.update(t[0] for t,entry in index.items() if entry['risks'])
    for entry in index.values():
        end = entry['end']
        entry['right_boundary'] = ('review' if end in untrusted else 'title' if end<len(layout.raw)
                                   else 'open_end' if entry['open_end'] else 'end')
    return index


def _options(card, row, span, excluded):
    """Use only original hits. Never relocate to a similarly spelled alternative."""
    scoped = [p for p in row['fields']['h']['hits'] if inside(p,span)
              and not any(intersects(p,q) for q in excluded)]
    if len(scoped)<=1:
        return scoped
    # Only two already unambiguous neighbors in consistent source order may
    # break a remaining tie. Do not bootstrap one ambiguous row from another.
    ordered = [(r['idx'],p) for r in card['rows'] if (p:=r['original_fields']['h']['pos'])
               and inside(p,span) and not any(intersects(p,q) for q in excluded)]
    if any(a[1] > b[0] for (_,a),(_,b) in zip(ordered,ordered[1:])):
        return scoped
    left = [p[1] for i,p in ordered if i<row['idx']]
    right = [p[0] for i,p in ordered if i>row['idx']]
    if not left or not right:
        return scoped
    return [p for p in scoped if inside(p,(left[-1],right[0]))]


def _resolve_names(layout,cards,index):
    excluded = sorted({region for c in cards for _,region in zones(layout,c)})
    resolved = []
    claims = defaultdict(list)

    def claim(p, card, row):
        # A longer name in a different formula may contain the full short
        # name. Index every occupied character, not just equal span pairs.
        for offset in range(*p):
            claims[offset].append((card, row))

    for c in cards:
        t = c['title']['pos']
        entry = index.get(t)
        c['target'] = target(layout,c['win'],c['title'])
        c['limit'] = min(c['visible'][1],entry['end']) if entry else c['visible'][1]
        if not entry or obj(c['raw']).get('kind')=='mention':
            continue
        scope = (max(entry['start'],c['visible'][0]), c['limit'])
        for r in c['rows']:
            h = r['fields']['h']
            if h['pos']:
                claim(h['pos'],c,r)
                continue
            if (h['error']!='ambiguous' or entry['risks'] or c['duplicate_id'] or c['holds']
                    or obj(r['raw']).get('op') or obj(r['raw']).get('c')):
                continue
            if entry['right_boundary']=='review' and any(p[1]>entry['end'] for p in h['hits']):
                continue
            options = _options(c,r,scope,excluded)
            if len(options)==1 and not _POSSIBLE_TITLE.search(layout.raw,scope[0],options[0][0]):
                claim(options[0],c,r)
                resolved.append((c,r,scope,options[0]))
            elif len(options)>1:
                for candidate in options:
                    claim(candidate,c,r)
    for c,r,scope,p in resolved:
        # Neighboring windows sometimes join two names belonging to the
        # same title. Keep the target's segmentation and diagnose the context
        # mismatch in reconcile(). Another owner is always a veto.
        if any(other['title']['pos']!=c['title']['pos'] or
               (other['win']==c['win'] and row is not r)
               for offset in range(*p) for other,row in claims[offset]):
            continue
        ev = r['fields']['h']
        change(layout,c,r,'h',ev['q'],layout.cite(p),None,p,'unique_herb_in_formula',
               basis=dict(range=scope,hits=ev['hits'],title=c['title']['pos'],
                          excluded_zones=[q for q in excluded if any(intersects(q,h) for h in ev['hits'])]))
        ev.update(pos=p,error='')
    for c in cards:
        for r in c['rows']:
            r['target'] = target(layout,c['win'],r['fields']['h'])
        neighbors(c,scoped=True)


def index_cards(layout,cards,responses):
    initialize(cards)
    heading_aid(layout,cards)
    risks = title_risks(layout,cards)
    protect_titles(layout,cards,risks)
    intervals = _index(layout,cards,dict(responses),risks)
    _resolve_names(layout,cards,intervals)
    return list(intervals.values())
