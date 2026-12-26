"""Bounded recovery, independent of scoring, gold data and the HTTP provider."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict, replace
from hashlib import sha256
import re

from .autodl import Settings
from .journal import attempt
from .planning import WindowPlanner
from .protocol import INPUT_VERSION, SCHEMA_VERSION, Cards, fingerprint
from .screen import screen

RETRY = frozenset({'timeout','connection','rate_limit','server_error','transport_error','empty',
                   'whitespace','invalid_json','truncated','invalid_response','schema_error',
                   'unusable_document','incomplete'})
SPLIT = frozenset({'timeout','invalid_response','empty','whitespace','invalid_json','schema_error',
                   'truncated','unusable_document','oversize'})
STOP = frozenset({'authentication','model_unavailable','model_mismatch','redirect','unsafe_response',
                  'budget_limit','request_rejected','unsafe_payload'})


@dataclass(frozen=True)
class RecoveryPlan:
    version: str='resilient-1.0'
    mode: str='W3'
    max_chars: int=1200
    context_chars: int=360
    retries: int=1
    depth: int=2
    minimum: int=18
    requests: int=10
    token_ceiling: int=16384

    def __post_init__(self):
        if (self.retries not in (0,1) or not 0<=self.depth<=2 or not 1<=self.requests<=14
                or not 1<=self.minimum or not 128<=self.token_ceiling<=32768
                or not re.fullmatch(r'resilient-[0-9.]+',self.version)):
            raise ValueError('unbounded policy')


@dataclass
class Execution:
    leaves: list=field(default_factory=list)
    trace: list=field(default_factory=list)
    roots: list=field(default_factory=list)
    stopped: str=''

    def check(self,layout):
        cursor=0
        for (_,l,r,_),res in self.leaves:
            if l!=cursor or r<=l: raise ValueError('overlapping or missing target')
            cursor=r
        if cursor!=len(layout.blocks): raise ValueError('missing suffix')
        return self


def assess(raw,layout,win,level,settings,rules=None):
    if not isinstance(raw,dict): raw={'status':'invalid_response'}
    known={'ok','authentication','server_error','redirect','rate_limit','connection','timeout',
           'model_unavailable','request_rejected','unsafe_response','invalid_response',
           'incomplete','transport_error','truncated','empty','whitespace','schema_error','invalid_json'}
    status=raw.get('status')
    if not isinstance(status,str) or status not in known: status='invalid_response'
    out={k:raw[k] for k in ('http','model','finish','usage','diagnostic','document') if k in raw}
    info=out.get('diagnostic') or {}
    out.update(status=status,usable=False,json_ok=status in ('ok','schema_error'),schema_ok=status=='ok',
               reason=info.get('reason',status),state='recoverable_failure' if status in RETRY else 'permanent_failure')
    if status not in ('ok','schema_error'):
        out.pop('document',None)
        return out
    if out.get('model')!=settings.model:
        out.pop('document',None)
        out.update(status='model_mismatch',reason='model_mismatch',state='permanent_failure')
        return out
    judged=screen(raw.get('document'),layout,win,level)
    if judged.usable and not any(f['rows'] for f in judged.document['formulas']) and rules:
        _,l,r,_=win
        lo,hi=layout.bounds((l,r))
        for f in rules.get('formulas',[]):
            for row in f['rows']:
                try:
                    a,_=layout.point(row['herb']['source']['sources'][0])
                    if lo<=a<hi:
                        judged.usable=False
                        judged.reason='empty_with_rule_evidence'
                except (KeyError,IndexError,TypeError,ValueError):
                    pass
    if not judged.usable:
        out.update(status='unusable_document' if status=='ok' else status,reason=judged.reason,state='recoverable_failure')
    else:
        partial=status=='schema_error' or bool(judged.defects)
        out.update(usable=True,reason=judged.reason,state='partial' if partial else 'complete')
    out['defects']=judged.defects
    return out


def collect_resilient(client,layout,*,settings=Settings(),rules=None,level=2,experiment='cards46',
                      formal=False,plan=RecoveryPlan(),trial='',initial=None):
    """Use trial only for preregistered independent replicates. Input trials are reusable on restart.

    initial maps disjoint root windows to already paid historical results. Only failed
    roots enter the recovery branch. All successful roots stay untouched.
    """
    if trial and not re.fullmatch('[A-Za-z0-9_.-]{1,40}',trial): raise ValueError('unsafe trial')
    if level!=2 and rules is not None: raise ValueError('hints require complete layout')
    planner=WindowPlanner(layout,rules,context=plan.context_chars,max_chars=plan.max_chars,max_tokens=settings.max_tokens)
    run=Execution()
    planned=list(planner.plan(plan.mode))
    if initial is not None and set(initial)!=set(planned): raise ValueError('unpaired initial windows')
    schema_hash=fingerprint(Cards.model_json_schema())
    def unresolved(w,why):
        run.leaves.append((w,dict(status=why,source='unresolved_window',reason=why,usable=False)))

    def visit(w,depth,parent,root,counter,reason='first',historical=None):
        a,l,r,b=w
        scope=planner.l.bounds((l,r))
        current=settings
        retry_of=None
        for number in range(plan.retries+1):
            if run.stopped or counter[0]>=plan.requests:
                unresolved(w,run.stopped or 'root_call_limit')
                return
            if number==0 and historical is not None:
                obj=assess(historical,layout,w,level,current,rules)
                result=dict(obj,**{k:historical[k] for k in ('request_id','elapsed','cache_key')},
                            cache_hit=True,historical=True)
            else:
                view=layout.wire(w,level)
                if rules is not None: view['hints']=layout.hints(rules,w)
                try:
                    payload=client.prepare(current,view)
                except ValueError as exc:
                    if str(exc) not in ('oversize','unsafe_payload'): raise
                    result=dict(status=str(exc),reason=str(exc),state='not_sent',cache_hit=False,usable=False)
                else:
                    identity=dict(origin=client.origin,text=layout.text_hash,layout=layout.layout_hash,window=list(w),
                                  view=fingerprint(view),model=current.model,prompt=current.prompt,level=level,
                                  protocol=INPUT_VERSION,schema=SCHEMA_VERSION,schema_hash=schema_hash,
                                  body=sha256(payload).hexdigest(),timeout=current.timeout,trial=trial,
                                  strategy=plan.version,attempt=number,parent=retry_of)
                    result=attempt(client,identity=identity,settings=current,payload=payload,
                                   sample=layout.ident,experiment=experiment,formal=formal,retry_of=retry_of,
                                   assess=lambda raw:assess(raw,layout,w,level,current,rules))
            if result.get('request_id'): counter[0]+=1
            status=result['status']
            rid=result.get('request_id')
            event={k:result.get(k) for k in ('request_id','cache_key','http','status','reason','state','usage','model',
                   'finish','elapsed','cache_hit','usable','diagnostic','json_ok','schema_ok','historical')}
            event.update(window=list(w),span=scope,parent=parent,root=root,depth=depth,retry=number,
                         max_tokens=current.max_tokens,trigger=reason,estimated_tokens=planner.estimate(l,r),
                         strategy=plan.version,source='unresolved_window')
            run.trace.append(event)
            if result['usable']:
                source=('model_split_recovered' if depth else 'model_retry' if number else
                        'model_partial_salvage' if result['state']=='partial' else 'model_first_pass')
                event.update(source=source,partial=result['state']=='partial',
                             terminal='recovered' if depth or number else result['state'])
                run.leaves.append((w,dict(result,source=source)))
                return
            if status in STOP: run.stopped=status
            if number>=plan.retries or status not in RETRY or not rid: break
            if status=='truncated':
                if current.max_tokens>=plan.token_ceiling: break
                current=replace(current,max_tokens=min(2*current.max_tokens,plan.token_ceiling))
            parent=retry_of=rid
            reason=status
            if not result['cache_hit']: client.sleep(2**(number+1))
        children=planner.split(w,plan.minimum) if depth<plan.depth and status in SPLIT and level>0 else []
        if children and not run.stopped and plan.requests-counter[0]>=len(children):
            event['terminal']='split'
            for child in children:
                visit(child,depth+1,rid or parent,root,counter,status)
            return
        event['terminal']='unresolved'
        run.leaves.append((w,dict(result,source='unresolved_window')))
    for index,w in enumerate(planned):
        counter=[0]
        start=len(run.leaves)
        visit(w,0,None,index,counter,historical=initial.get(w) if initial else None)
        leaves=run.leaves[start:]
        usable=sum(res['usable'] for _,res in leaves)
        run.roots.append(dict(window=list(w),span=layout.bounds(w[1:3]),leaves=len(leaves),usable=usable,
                              attempts=counter[0],state=('unresolved' if usable==0 else 'partially_recovered'
                              if usable<len(leaves) else 'recovered' if counter[0]>1 else leaves[0][1]['state'])))
    return run.check(layout)
