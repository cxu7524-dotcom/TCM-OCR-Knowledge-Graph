"""Validate membership as one relation. No drug list or allowed-dose grammar."""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy

from .anchors import (amounts, arr, change, inside, intersects, issue, literal, obj, pos,
                      quantity_count, scan, string, warn)
from ..semantic_card.layout import citation_ranges
from ..semantic_card.protocol import Shared
from .protocol import Quantity
from .verification import scope_risk


def full_span(value):
    matches = [interval for interval in value.get('whole',[]) if inside(value.get('pos'),interval)]
    return matches[0] if len(matches)==1 else None


def inspect_group(layout, card, group, members, *, single):
    """The group must reference anchored members of the same card and same condition."""
    ev = scan(layout,card['win'],group.get('q'),string(group.get('v')),allow_space=True)
    anchors = [pos(x,'h') for x in members]
    found = [p for p in anchors if p]
    errors = []
    ids = [string(x) for x in arr(group.get('ids'))]
    try:
        (Quantity if single else Shared).model_validate(group)
    except (TypeError,ValueError):
        errors.append('invalid_group_schema')
    if len(ids)<2 or len(set(ids))!=len(ids) or len(members)!=len(ids) or '' in ids:
        errors.append('group_member_ids')
    if len(set(found)) != len(ids):
        errors.append('group_unplaced_member')
    if len({(pos(r,'c'),string(obj(r['raw']).get('op'))) for r in members})>1:
        errors.append('group_cross_condition')
    if ev['error']=='ambiguous' and found:
        last = max(found)
        right = next(x['next'] for x in members if pos(x,'h')==last)
        allowed = [p for p in ev['hits'] if inside(p,(last[1],min(right,card['limit'])))]
        if len(allowed)==1:
            ev.update(pos=allowed[0],error='')
    q = full_span(ev)
    if not ev['pos'] or not q:
        errors.append('group_'+(ev['error'] or 'quote_ambiguous'))
    else:
        marker = string(group.get('m'))
        text = literal(layout,q)
        marker_hits = citation_ranges(text, marker, 0, len(text), allow_space=layout.compiler_version=='2.0')
        if not marker_hits:
            errors.append('scope_word_not_in_quote')
        # Include adjacent count even when the model quoted only the final 各... .
        width = 9
        count = quantity_count(text)
        if count is None and marker_hits:
            left, right = marker_hits[0]
            count = quantity_count(layout.raw[max(card['visible'][0],q[0]+left-width):q[0]+right+1])
        if count is not None and count!=len(ids):
            errors.append('declared_member_count')
        if found:
            t = card['title']['pos']
            if t and (min(found)[0] < t[1] or max(found)[1] > card['limit'] or
                      not inside(q,(t[1],card['limit']))):
                errors.append('group_cross_title')
            if max(found)[1] > ev['pos'][0]:
                errors.append('scope_order_conflict')
            span = (min(found)[0], ev['pos'][1])
            for other in card['rows']:
                if any(other is r for r in members):
                    continue
                if intersects(pos(other,'h'),span):
                    errors.append('group_nonmember_between')
                if intersects(pos(other,'d'),span):
                    errors.append('intervening_independent_dose')
                if intersects(pos(other,'c'),span):
                    errors.append('condition_boundary')
            if any(intersects(p,ev['pos']) for p in found):
                errors.append('dose_herb_overlap')
        if any(layout.requires_review(v) for v in found+[q]):
            errors.append('group_source_review')
        elif layout.ocr and found:
            # A confirmed character does not settle the member list. Preserve
            # flagged members and gaps, excluding unrelated processing text.
            extent = (min(found)[0],q[1])
            processing = [pos(r,'p') for r in members if pos(r,'p')]
            if (any(scope_risk(layout,v) for v in found+[q]+[pos(r,'c') for r in members])
                    or any(intersects(extent,flag) and not any(inside(flag,p) for p in processing)
                           for flag in getattr(layout,'scope_flags',layout.uncertain_regions))):
                errors.append('group_scope_requires_review')
    return ev,list(dict.fromkeys(errors))


def coalesce_claims(layout,card):
    """A relation already asserted for every member can be encoded once.

    Only exact repetition, identical qualifiers, a verbatim scope marker and a
    fully accounted interval qualify. Never infer a missing member.
    """
    grouped = defaultdict(list)
    for r in card['rows']:
        pt = pos(r,'d')
        if (pt and pos(r,'h') and not r['issues'] and not r['group'] and not r['listed']
                and not r['direct'] and string(r['id']) and pt[0]>card['visible'][0]):
            grouped[pt].append(r)
    for pt,members in grouped.items():
        if len(members)<2:
            continue
        body = literal(layout,pt)
        d = (pt[0]+1,pt[1]) if len(body)>1 and body[0] in '各俱均' else pt
        if layout.raw[d[0]-1] not in '各俱均':
            continue
        ids = [r['id'] for r in members]
        h = [pos(r,'h') for r in members]
        if h!=sorted(h) or len(set(ids))!=len(ids) or len(set(h))!=len(h):
            continue
        if any(not inside(p,(card['visible'][0],pt[0]-1)) for p in h):
            continue
        # A member with an independent amount, condition shift or unexplained
        # gap invalidates the proof. Require every character to be accounted for.
        pts = sorted([q for r in members for q in (pos(r,'h'),pos(r,'p')) if q and q[0]<pt[0]])
        if pts[-1][1]!=d[0]-1 or any(a[1]!=b[0] for a,b in zip(pts,pts[1:])):
            continue
        if any(amounts(layout).search(literal(layout,pos(r,'p'))) for r in members):
            continue
        scope = (d[0]-1,d[1])
        group = dict(q=layout.cite(scope),v=literal(layout,d),m=layout.raw[d[0]-1],ids=ids)
        ev,errors = inspect_group(layout,card,group,members,single=True)
        if errors:
            continue
        for r in members:
            change(layout,card,r,'d',r['fields']['d']['q'],group,pt,d,meaning=pt!=d,
                   rule='repeated_binding_with_literal_scope',basis=dict(positions=h,scope=scope))
            r.update(group=group,group_key='coalesced-'+str(pt[0]),member_positions=h)
            r['fields']['d'] = deepcopy(ev)


def validate_groups(layout, card, single=False):
    raw_groups = [obj(g) for g in arr(obj(card['raw']).get('g'))]
    gids = Counter(string(g.get('i')) for g in raw_groups)
    by_id = defaultdict(list)
    for r in card['rows']:
        by_id[string(r['id'])].append(r)
    ledger = []
    for index,g in enumerate(raw_groups):
        ids = [string(x) for x in arr(g.get('ids'))]
        rows = [r for k in dict.fromkeys(ids) for r in by_id.get(k,[])]
        ev,errors = inspect_group(layout,card,g,rows,single=single)
        if not single and gids[string(g.get('i'))] != 1:
            errors.append('duplicate_group_id')
        if any(len(by_id[i])!=1 for i in ids):
            errors.append('missing_or_duplicate_member')
        if any(len(r['listed'])!=1 for r in rows):
            errors.append('multiple_memberships')
        redundant = {}
        if single:
            for r in rows:
                claim = string(obj(r['raw']).get('d'))
                if not claim:
                    continue
                direct = scan(layout,card['win'],claim,allow_space=True)
                # A duplicated *identical* quantity may be canonicalized. An
                # explicit absence, doubt or different position is a conflict.
                if (direct['pos'] and ev['pos'] and direct['pos'] in (ev['pos'],full_span(ev))
                        and direct['value'] in (ev['value'],literal(layout,full_span(ev)))):
                    redundant[r['idx']] = direct
                else:
                    errors.append('simultaneous_individual_claim')
        else:
            # Contradictory real groups or independent doses cannot be repaired by precedence.
            for r in rows:
                d = string(obj(r['raw']).get('d'))
                if d == '@'+string(g.get('i')):
                    continue
                if not (d.startswith('@') and d[1:] and not r['direct'] and len(r['listed'])==1):
                    errors.append('competing_dose_claim')
        ledger.append((index,g,rows,ev,errors,redundant))
    occurrences = Counter(ev['pos'] for _,_,_,ev,_,_ in ledger if ev['pos'])
    for index,g,rows,ev,errors,redundant in ledger:
        if ev['pos'] and occurrences[ev['pos']]>1:
            errors.append('conflicting_groups_at_position')
        for r in rows:
            if errors:
                for name in dict.fromkeys(errors):
                    issue(r,'members',name)
                # A source-review hold does not invalidate a unique member-bounded citation.
                if (layout.compiler_version == '2.0' and ev['pos'] and not pos(r,'d')
                        and r['group']==g and set(errors) <= {'group_source_review','group_scope_requires_review'}):
                    change(layout,card,r,'d',g.get('q'),layout.cite(ev['pos']),None,ev['pos'],
                           'unique_shared_position',basis=dict(positions=[pos(x,'h') for x in rows]))
                    r['fields']['d'] = deepcopy(ev)
                continue
            d = string(obj(r['raw']).get('d'))
            if r['idx'] in redundant:
                change(layout,card,r,'d',d,g,redundant[r['idx']]['pos'],ev['pos'],
                       'identical_dose_redeclared',basis=dict(positions=[pos(x,'h') for x in rows]))
            elif not single and not r['direct']:
                change(layout,card,r,'d',d,'@'+g['i'],pos(r,'d'),ev['pos'],
                       'dangling_reference_unique_membership',meaning=True,
                       basis=dict(group=g,positions=[pos(x,'h') for x in rows]))
                r.update(group=g,state='positive')
            elif not pos(r,'d') and ev['pos']:
                change(layout,card,r,'d',g.get('q'),layout.cite(ev['pos']),None,ev['pos'],
                       'unique_shared_position',basis=dict(group=g,positions=[pos(x,'h') for x in rows]))
            r['fields']['d'] = deepcopy(ev)
            r['group_key'] = string(g.get('i')) or 'G'+str(index+1)
            r['member_positions'] = sorted(pos(x,'h') for x in rows)
        card.setdefault('group_audit',[]).append(dict(index=index,group=g,
             field=ev,errors=list(dict.fromkeys(errors)),members=[r['idx'] for r in rows]))
    for r in card['rows']:
        if not r['issues']:
            continue
        if any(x['rule'] in ('dangling_reference_unique_membership','identical_dose_redeclared')
               for x in r['changes']):
            continue
        for name in r['issues']:
            issue(r,'dose',name)
    coalesce_claims(layout,card)


def check_bindings(cards):
    """One physical mention cannot silently be assigned incompatible owners across windows."""
    mentioned = defaultdict(list)
    amounts = defaultdict(list)
    for c in cards:
        for r in c['rows']:
            if not r['target']:
                continue
            if pos(r,'h'):
                mentioned[pos(r,'h')].append((c,r))
            if pos(r,'d'):
                amounts[pos(r,'d')].append((c,r))
    for _,values in mentioned.items():
        if len(values)<2:
            continue
        def identity(c,r):
            return (c['title']['pos'],pos(r,'d'),pos(r,'c'),pos(r,'p'),
                    string(obj(r['raw']).get('op')),r['state'],r['group'] is not None)
        if len({identity(c,r) for c,r in values})==1:
            for c,r in values[1:]:
                r['duplicate'] = True
                issue(r,'herb','duplicate_occurrence')
        else:
            for c,r in values:
                issue(r,'owner','same_mention_conflicting_claims')
    for _,values in amounts.items():
        if len(values)<2:
            continue
        if len({pos(r,'h') for _,r in values})==1:
            continue
        titles = {c['title']['pos'] for c,_ in values}
        groups = {full_span(r['fields']['d']) if r['group'] else None for _,r in values}
        if len(titles)>1 or len(groups)>1 or None in groups:
            for c,r in values:
                issue(r,'dose','same_amount_different_relations')


def isolate_groups(cards):
    """Uncertain identity or scope propagates only inside the affected group."""
    groups = defaultdict(list)
    for c in cards:
        for r in c['rows']:
            if r['group'] and pos(r,'d'):
                groups[c['title']['pos'],pos(r,'d')].append(r)
    for members in groups.values():
        # Only target rows enter the shared record. A declaration made in a
        # context column is not a substitute for the other target's agreement.
        targets = [r for r in members if r['target'] and not r.get('duplicate')]
        projected = {pos(r,'h') for r in targets}
        for r in targets:
            if r.get('member_positions') and set(r['member_positions'])!=projected:
                issue(r,'members','incomplete_or_conflicting_group_across_targets')
        # Each target must be represented by one physical group, even when
        # two windows choose different amounts for the same context mention.
        if any(any(k in ('herb','h','owner','composition','op','c','condition','members','shared')
                       for k,_ in r['holds']) or any(why in ('model_uncertain','scope_order_conflict',
                       'dose_outside_card','group_source_review','intervening_amount','same_amount_different_relations')
                       for _,why in r['holds']) for r in members):
            for r in members:
                issue(r,'members','group_scope_not_proven')
