"""Hint-free extraction on physical columns. No rule detector or reference data.

Reuse the metered client interface, idempotent per-attempt journal and the bounded
recovery limits. An independent window calculation is necessary even on a retry:
the legacy planner scores cuts by formula titles and dosage expressions.
"""
from __future__ import annotations

from dataclasses import replace
from hashlib import sha256
import re
from typing import Callable

from ..semantic_card.execution import Execution, RecoveryPlan, RETRY, SPLIT, STOP
from ..semantic_card.journal import attempt
from ..semantic_card.budget import BudgetStop
from ..semantic_card.protocol import Cards, INPUT_VERSION, SCHEMA_VERSION, fingerprint
from .coverage import inspect_window

def physical_roots(layout, plan):
    return list(layout.windows(plan.max_chars, plan.context_chars))

def split_physical(layout, window, plan):
    """Bisect by the number of original characters, never by semantic content."""
    _, left, right, _ = window
    start, end = layout.bounds((left, right))
    options = [(abs(2 * block['offset'] - start - end), i)
               for i, block in enumerate(layout.blocks)
               if left < i < right and start + plan.minimum <= block['offset'] <= end - plan.minimum]
    if not options:
        return []
    cut = min(options)[1]
    def extend(a, b):
        lo, hi = a, b
        l, r = layout.bounds((a, b))
        while lo and l - layout.bounds((lo, a))[0] < plan.context_chars:
            lo -= 1
        while hi < len(layout.blocks) and layout.bounds((b, hi))[1] - r < plan.context_chars:
            hi += 1
        return lo, a, b, hi
    return [extend(left, cut), extend(cut, right)]

def check_windows(layout, windows):
    cursor = 0
    for lo, start, end, hi in windows:
        if not (0 <= lo <= start == cursor < end <= hi <= len(layout.blocks)):
            raise ValueError('targets must be disjoint, visible and exhaustive')
        cursor = end
    if cursor != len(layout.blocks):
        raise ValueError('incomplete target coverage')

def assess(response, settings, schema):
    """Only protocol-level recovery. Never regenerate based on semantic quality."""
    raw = response if isinstance(response, dict) else {}
    result = {k: raw[k] for k in ('status','http','model','finish','usage','diagnostic','document') if k in raw}
    status = result.get('status', 'invalid_response')
    obj = result.get('document')
    ok = status in {'ok','schema_error'}
    valid = False
    if ok and result.get('model') != settings.model:
        status = 'model_mismatch'
        result.pop('document', None)
        ok = False
    if ok:
        try:
            schema.model_validate(obj)
            valid = True
        except (ValueError, TypeError):
            pass
        if not isinstance(obj, dict) or not isinstance(obj.get('formulas'), list):
            status = 'unusable_document'
            ok = False
        else:
            status = 'ok' if valid else 'schema_error'
    uncertain = status in {'timeout','connection','transport_error'} and (
        not isinstance(result.get('usage'),dict) or result['usage'].get('input') is None)
    return dict(result, usable=ok, status=status, reason=status, schema_ok=valid,
                json_ok=raw.get('status') in ('ok','schema_error'),
                state='uncertain' if uncertain else ('complete' if valid else 'partial') if ok else
                      ('recoverable_failure' if status in RETRY else 'permanent_failure'))

def collect(client, layout, *, settings, experiment, plan=RecoveryPlan(mode='W0'),
            windows=None, trial='', formal=False, schema=Cards, protocol=SCHEMA_VERSION,
            transform: Callable | None=None, prior=None, observe=None, only_window=None):
    """All accepted and failed terminal targets are returned in reading order.

    windows is only for registered same-boundary control arms. prior maps exact
    window tuples to authenticated, matching historical first results. No source
    data or settings are obtained from a local semantic detector. only_window is
    for a paired development probe on one registered root, never a whole result.
    """
    if not re.fullmatch(r'[A-Za-z0-9_.-]{0,40}',trial):
        raise ValueError('trial id')
    if windows is None and plan.mode != 'W0':
        raise ValueError('only physical planning is supported')
    roots = physical_roots(layout, plan) if windows is None else [tuple(w) for w in windows]
    check_windows(layout, roots)
    if only_window is not None:
        if formal or tuple(only_window) not in roots:
            raise ValueError('unregistered probe window')
        roots = [tuple(only_window)]
    if prior and not set(prior).issubset(roots):
        raise ValueError('unknown cached window')
    run = Execution()
    focused = set()
    schema_hash = fingerprint(schema.model_json_schema())

    def fail(w, reason):
        run.leaves.append((w, dict(status=reason, reason=reason, source='unresolved_window', usable=False)))

    def visit(w, root, depth, parent, left, cause='first', focus=False):
        current = settings
        retry_of = None
        for retry in range(1 if focus else plan.retries+1):
            if run.stopped or left[0] <= 0:
                fail(w, run.stopped or 'root_call_limit')
                return
            view = layout.wire(w, 2)
            if transform:
                view = transform(view, w)
            if focus:
                view = dict(view, target_check=dict(start='B'+str(w[1]+1), end='B'+str(w[2]),
                    instruction='上次仅引用上下文。只核对目标列及其续方，按原协议返回。仅有论说可记 notes，确无内容返回空数组，不得补造。'))
            if 'hints' in view:
                raise ValueError('hints forbidden')
            try:
                payload = client.prepare(current, view)
            except ValueError as exc:
                if str(exc) not in ('oversize','unsafe_payload'):
                    raise
                result = dict(status=str(exc), state='not_sent', usable=False)
            else:
                identity = dict(origin=client.origin, text=layout.text_hash, layout=layout.layout_hash,
                    window=list(w), view=fingerprint(view), model=current.model, prompt=current.prompt,
                    level=2, protocol=INPUT_VERSION, schema=protocol, schema_hash=schema_hash,
                    body=sha256(payload).hexdigest(), timeout=current.timeout, trial=trial,
                    strategy='target-recheck-1.0' if focus else 'primary-1.0',
                    attempt=retry, parent=parent if focus else retry_of)
                if depth==0 and not retry and not focus and prior and w in prior:
                    old = prior[w]
                    if old['body'] != identity['body']:
                        raise ValueError('mismatched historical body')
                    saved = old['result']
                    result = dict(assess(saved,current,schema),cache_hit=True,historical=True,
                                  **{k:saved.get(k) for k in ('request_id','cache_key','elapsed','settings')})
                else:
                    try:
                        result = attempt(client,identity=identity,settings=current,payload=payload,
                            experiment=experiment,sample=layout.ident,formal=formal,retry_of=retry_of,
                            assess=lambda raw:assess(raw,current,schema))
                    except BudgetStop as exc:
                        if str(exc) != 'task_request_limit':
                            raise
                        result = dict(status='task_request_limit',state='not_sent',usable=False)
                        run.stopped = result['status']
            status = result['status']
            rid = result.get('request_id')
            if rid:
                left[0] -= 1
            event = {k:v for k,v in result.items() if k!='document'}
            event.update(window=list(w), span=layout.bounds(w[1:3]), parent=parent,
                         root=root,depth=depth,retry=retry,trigger=cause,max_tokens=current.max_tokens)
            coverage = inspect_window(layout,w,result)
            event['coverage'] = {k:coverage[k] for k in ('reason','counts','review','recoverable')}
            missed = coverage['recoverable'] and transform is None
            if missed:
                event.update(document=result['document'],terminal='context_only',
                             source='target_check_failed')
            run.trace.append(event)
            if observe:
                observe(event)
            if missed:
                if rid and root not in focused and left[0] > 0 and plan.retries:
                    focused.add(root)
                    visit(w,root,depth,rid,left,'context_only',focus=True)
                else:
                    run.leaves.append((w,dict(result,usable=False,status='context_only',
                                    reason='context_only',source='unresolved_window',state='unresolved')))
                return
            if result['usable']:
                kind = ('target_recheck' if focus else 'model_split_recovered' if depth else 'model_retry' if retry else
                        'model_partial_salvage' if result['state']=='partial' else 'model_first_pass')
                event.update(terminal='recovered' if retry or depth or focus else result['state'],source=kind)
                run.leaves.append((w,dict(result,source=kind)))
                return
            if status in STOP or result.get('state') in {'uncertain','in_flight'}:
                run.stopped = status
                break
            if focus or retry >= plan.retries or status not in RETRY or not rid:
                break
            if status == 'truncated':
                if current.max_tokens >= plan.token_ceiling:
                    break
                current = replace(current, max_tokens=min(current.max_tokens*2,plan.token_ceiling))
            parent = retry_of = rid
            cause = status
            if not result.get('cache_hit'):
                client.sleep(2**(retry+1))
        children = split_physical(layout,w,plan) if not focus and depth < plan.depth and status in SPLIT else []
        if not run.stopped and children and left[0] >= len(children):
            event['terminal']='split'
            for child in children:
                visit(child,root,depth+1,rid or parent,left,status)
        else:
            event['terminal']='unresolved'
            run.leaves.append((w,dict(result,source='unresolved_window')))

    for i,w in enumerate(roots):
        left=[plan.requests]
        start=len(run.leaves)
        visit(w,i,0,None,left)
        values = run.leaves[start:]
        usable = sum(bool(v['usable']) for _,v in values)
        state = ('unresolved' if not usable else 'partially_recovered' if usable<len(values) else
                 'recovered' if plan.requests-left[0]>1 else values[0][1]['state'])
        run.roots.append(dict(window=list(w),span=layout.bounds(w[1:3]),
                              leaves=len(values),usable=usable,attempts=plan.requests-left[0],state=state))
    if only_window is not None:
        cursor = roots[0][1]
        for (_,a,b,_),_result in run.leaves:
            if cursor != a or b <= a:
                raise ValueError('incomplete probe')
            cursor = b
        if cursor != roots[0][2]:
            raise ValueError('incomplete probe')
        return run
    return run.check(layout)
