"""Volume-local title evidence. A hold never edits the quoted heading."""
from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from ..semantic_card.layout import GroundingError, Layout
from ..semantic_card.protocol import fingerprint
from .anchors import inside, intersects, issue, obj, proof

VERSION = 'title-review-1.0'


def _point(layout, citation, window):
    if not isinstance(citation, str):
        return None
    try:
        options = layout.matches(citation, visible=layout.bounds((window[0], window[-1])))
    except GroundingError:
        return None
    return options[0] if len(options) == 1 else None


def _from_source(layout, form):
    name = form.get('name_field') or {}
    source = name.get('source') or {}
    spans = []
    for ev in source.get('sources') or []:
        ref = ev.get('block_ref')
        if ref not in layout.by_ref:
            return None
        block = layout.blocks[layout.by_ref[ref]]
        a, b = ev.get('start'), ev.get('end')
        if (ev.get('page_id') != block['page_id'] or
                type(a) is not int or type(b) is not int or
                not (0 <= a < b <= len(block['text'])) or block['text'][a:b] != ev.get('quote')):
            return None
        spans.append((block['offset'] + a, block['offset'] + b))
    if not spans or any(x[1] != y[0] for x, y in zip(spans, spans[1:])):
        return None
    t = spans[0][0], spans[-1][1]
    return t if layout.raw[slice(*t)] == name.get('value') else None


def _overlaps(layout, doc):
    hits = defaultdict(list)
    for response in doc['raw_responses']:
        raw = response.get('document')
        if not isinstance(raw, dict) or response.get('status') not in ('ok', 'schema_error'):
            continue
        if fingerprint(raw) != response['document_hash']:
            raise ValueError('changed response body')
        w = response['window']
        forms = raw.get('formulas')
        if not isinstance(forms, list):
            continue
        for i, form in enumerate(forms):
            if not isinstance(form, dict) or not isinstance(form.get('a'), list):
                continue
            t = _point(layout, form.get('t'), w)
            if not t:
                continue
            for a in form['a']:
                if not isinstance(a, dict) or a.get('k') not in ('功效', '主治'):
                    continue
                q = _point(layout, a.get('q'), w)
                if q and intersects(t, q):
                    hits[t].append(dict(request_id=response.get('request_id'), index=i,
                                        kind=a['k'], citation=a['q'], span=q,
                                        contained=inside(q, t)))
    return hits


def _statistics(names):
    lengths = list(names.values())
    center = median(lengths) if lengths else None
    mad = median(abs(x - center) for x in lengths) if lengths else None
    threshold = center + 3 * 1.4826 * max(1, mad) if len(lengths) >= 8 else None
    return center, mad, threshold


def title_risks(layout, cards):
    """Bind by physical title span, including continuation cards from other windows.

    A length warning alone never changes the owner. Escalate a matching isolated
    heading only with two *other* concrete prefix collisions in this same layout.
    Never infer a replacement title or the position of a cut.
    """
    by_title = defaultdict(list)
    overlaps = defaultdict(list)
    for card in cards:
        t = card['title']['pos']
        if not t or obj(card['raw']).get('kind') == 'mention':
            continue
        by_title[t].append(card)
        for a in card['attrs']:
            q = a['text']['pos']
            if a['kind'] in ('功效','主治') and intersects(t,q):
                overlaps[t].append(dict(kind=a['kind'], span=q, citation=a['text']['q'],
                                        request_id=card['request'], evidence=proof(layout,q)))
    _, _, threshold = _statistics({t:t[1]-t[0] for t in by_title})
    outliers = {t for t in by_title if threshold is not None and t[1]-t[0] > threshold}
    standalone = {p for (_,s),p in layout.spans.items() if s is None}
    examples = {t for t in outliers & standalone if any(
        q[0] == t[0] and q[1] < t[1] for q in (hit['span'] for hit in overlaps[t]))}
    # Explicitly separated prefixes also establish this template. Two disjoint
    # locations are required, even when the same heading occurs in several windows.
    for t,entries in by_title.items():
        for c in entries:
            for a in c['attrs']:
                q = a['text']['pos']
                if (a['kind'] in ('主治','功效') and q and q[1]==t[0] and
                        (q[0],t[1]) in standalone and threshold is not None and
                        t[1]-q[0]>threshold and not layout.requires_review((q[0],t[1]))):
                    examples.add((q[0],t[1]))
    risks = {}
    for t, entries in by_title.items():
        signals = []
        if overlaps[t]:
            signals.append('title_attribute_overlap')
        if t in outliers:
            signals.append('volume_length_outlier')
        if not signals:
            continue
        peers = sorted(p for p in examples if not intersects(p,t))
        if not overlaps[t] and t in standalone and len(peers) >= 2:
            signals.append('repeated_isolated_prefix_conflict')
        high = signals != ['volume_length_outlier']
        risk = dict(signals=signals, high=high, overlap=overlaps[t], threshold=threshold,
                    supporting_titles=[proof(layout,p) for p in peers] if high and not overlaps[t] else [])
        risks[t] = risk
    return risks


def protect_titles(layout, cards, risks=None):
    """Apply a single risk decision per physical title to all of its claims."""
    if risks is None:
        risks = title_risks(layout, cards)
    for c in cards:
        risk = risks.get(c['title']['pos'])
        if not risk or obj(c['raw']).get('kind') == 'mention':
            continue
        c['title_risk'] = risk
        if risk['high']:
            reason = 'title_attribute_overlap' if risk['overlap'] else 'repeated_isolated_prefix_conflict'
            c['holds'].append(reason)
            for row in c['rows']:
                issue(row,'owner',reason)
        else:
            c['warnings'].append('volume_length_outlier')


def title_queue(pairs):
    """Use a single volume per call. Disagreement and length are independent signals.

    The length screen uses the median plus three rescaled median absolute deviations,
    a one-character dispersion floor, and eight distinct grounded titles at minimum.
    The screen is diagnostic. A long but authentic name is a legitimate outcome.
    """
    seen = set()
    names = {}
    pending = []
    for item, doc in pairs:
        layout = Layout(item)
        if (item['id'] != doc['id'] or layout.text_hash != doc['text_hash'] or
                layout.layout_hash != doc['layout_hash'] or doc.get('mode') != 'deepseek_primary'):
            raise ValueError('unpaired title audit')
        overlap = _overlaps(layout, doc)
        n_edges = Counter(e['entry_id'] for e in doc['graph']['edges'])
        for f in doc['formulas']:
            entry = f['entry_id']
            k = (doc['id'], entry)
            if k in seen:
                raise ValueError('repeated document entry')
            seen.add(k)
            pos = _from_source(layout, f)
            if not pos:
                continue
            refs = f['name_field']['source']['sources']
            address = tuple((x['page_id'], x['block_ref'], x['start'], x['end']) for x in refs)
            title = layout.raw[slice(*pos)]
            names[address] = len(title)
            pending.append(dict(item_id=doc['id'], entry_id=entry, pos=pos, title=title,
                                address=address, overlap=overlap.get(pos, []),
                                rows=len(f['rows']), edges=n_edges[entry]))
    center, mad, threshold = _statistics(names)
    alarms = []
    for row in pending:
        signals = []
        if row['overlap']:
            signals.append('title_attribute_overlap')
        if threshold is not None and len(row['title']) > threshold:
            signals.append('volume_length_outlier')
        if signals:
            alarms.append(dict(**row, signals=signals))
    return dict(version=VERSION, purpose='review_only', grounded_positions=len(names), median=center,
                mad=mad, threshold=threshold, tickets=alarms)
