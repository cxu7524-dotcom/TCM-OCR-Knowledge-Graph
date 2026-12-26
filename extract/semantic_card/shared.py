"""Constrain all candidate dose occurrences by the physical member interval.

No arbitrary first/last or proximity tie breaker. A processing overlap is a separate,
stricter operation from narrowing an over-wide quotation containing repeated values.
"""
from __future__ import annotations
import re
from .layout import GroundingError, ranges, single
from .reconcile import cite
from .compiler import DOSE, GROUP_MARKER, PREP, COMMENT, intersects

MARK = re.compile(r'(?:(?:以[上前]|已上|前三味)?[各俱均並并]|前三味|等[分份])')
PREPARATION = re.compile(r'[洗炙炒炮煆煅焙研煨浸蒸晒曬製制烘煮去淨净切碎飛飞搗捣]')
STOP = re.compile(r'若|如有|或加|每用|煎服|調服|送下|服之|右[件藥剉為]|上[件藥剉為]|各別|用水|加減|另方')
LONGER = re.compile(r'(?:半|[一二三四五六七八九十兩两]+[錢钱分厘釐銖铢])')


def processing_text(text):
    return bool(PREPARATION.search(text) and not any(p.search(text) for p in (DOSE,GROUP_MARKER,PREP,COMMENT,STOP))
                and not re.search(r'[加減换換]|[丸散湯飲丹方]$',text))


def _expressions(g):
    if not MARK.fullmatch(g.m): raise GroundingError('scope_marker')
    if g.m==g.v and g.v in ('等分','等份'):
        return ('各'+g.v,'俱'+g.v,'以上各'+g.v,'已上各'+g.v,g.v)
    if g.m in ('等分','等份'): raise GroundingError('scope_marker')
    if g.m=='各':
        return ('以上各'+g.v,'已上各'+g.v,'各'+g.v)
    return (g.m+g.v,)


def resolve(c,card,g,idx,positions,limits,candidates,banned,title):
    last=idx[-1]
    end,limit=positions[last][1],limits[last][1]
    prep=candidates[last]['p']
    if not c.dose_form(g.v): raise GroundingError('value_not_in_group')
    raw_choices=c.matches(g.q,'group')
    expressions=_expressions(g)
    options={}
    reason='outside_scope'
    for raw in raw_choices:
        if not title[1]<=raw[0]<raw[1]<=c.visible[1]: continue
        possible=list(ranges(c.raw,g.v,*raw))
        repeated=len(possible)>1
        if not possible: reason='value_not_in_group'
        for d in possible:
            if d[0]<end or d[1]>limit: continue
            # The value cannot be a prefix of a longer printed amount.
            if LONGER.match(c.raw[d[1]:limit]):
                reason='incomplete_amount'
                continue
            allowed=[(d[1]-len(e),d[1]) for e in expressions if d[1]-len(e)>=max(end,raw[0])
                     and c.raw[d[1]-len(e):d[1]]==e]
            if not allowed:
                reason='scope_marker'
                continue
            # Ordered spellings of the same scope at this value (以上各 > 各).
            expr=min(allowed)
            if g.v==g.m and expr==d==raw and g.v in ('等分','等份'):
                # The entire gap can supply a printed collective prefix omitted
                # from a short citation. Never cross another dose, herb or note.
                anchor=prep[1] if prep and prep[0]==end else end
                if anchor<d[0] and c.raw[anchor:d[0]] in ('各','俱','已上各','以上各'):
                    expr=(anchor,d[1])
            if any(intersects(zone,expr) for zone,_ in banned): reason='group_in_note';continue
            if PREP.search(c.raw,end,expr[0]) or STOP.search(c.raw,end,expr[0]):
                reason='group_in_note'
                continue
            if raw[1]!=expr[1] and not repeated:
                reason='unverified_suffix'
                continue
            before=c.raw[raw[0]:expr[0]]
            prefix=False
            if before:
                if raw[0]>=end and prep and (raw[0],expr[0])==prep:
                    # R2 preserves the verified single-character actions already separated by v3.
                    if not ((c.stage>=3 or before in ('炙','焙','煨','炒')) and prep[0]==end and c.level==2 and processing_text(before)
                            and all(kind!='unknown' for a,z,_,_,kind in c.l.slices if a<expr[1] and prep[0]<z)
                            and not any(intersects(zone,prep) for zone,_ in banned)
                            and c.l.matches(c.l.cite(prep),2,c.visible)==[prep]
                            and c.l.matches(c.l.cite(expr),2,c.visible)==[expr]):
                        reason='processing_dose_overlap'
                        continue
                    prefix=True
                elif not repeated:
                    reason='unverified_prefix'
                    continue
                elif raw[0]>=end and not (GROUP_MARKER.search(before) or DOSE.search(before)):
                    reason='unverified_prefix'
                    continue
            if prep and intersects(prep,expr):
                reason='processing_dose_overlap'
                continue
            # An intervening collective expression is deliberately left in the candidate
            # list until ties have been detected. It cannot establish a unique dose.
            options[d]=(expr,raw,prefix,repeated)
    proof=c.proofs[-1]
    proof['dose_candidates']=list(options)
    if len(options)!=1:
        proof['status']='ambiguous' if options else reason
        raise GroundingError(proof['status'])
    d=next(iter(options))
    expr,raw,prefix,repeated=options[d]
    between=c.raw[end:expr[0]]
    if prep and end<=prep[0]<prep[1]<=expr[0]:
        between=c.raw[end:prep[0]]+c.raw[prep[1]:expr[0]]
    if between and (GROUP_MARKER.search(between) or DOSE.search(between) or STOP.search(between)
                    or COMMENT.search(between) or PREP.search(between)):
        raise GroundingError('intervening_amount_or_scope')
    if repeated and between: raise GroundingError('unexplained_scope_gap')
    proof.update(selected=expr,status='located',selected_value=d)
    if raw!=expr or len(raw_choices)>1 or repeated:
        c.amendments.append(dict(window=c._window_id,formula=card.id,group=g.i,
            change='shared_processing_prefix' if prefix else 'constrained_scope',
            raw_quote=g.q,raw_span=raw,resolved_quote=cite(c,expr),resolved_span=expr,
            processing_span=prep,shared_expression_span=expr,dose_value_span=d,
            member_positions=[positions[k] for k in idx],raw_candidates=raw_choices,
            amendment_reason='exact_final_processing' if prefix else 'unique_scope_after_all_members'))
    return expr,d
