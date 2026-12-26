"""Opt-in clean-text path. Model failure is explicit and never silently scores as B or C."""
from __future__ import annotations

from copy import deepcopy

from .compiler import Compiler
from .layout import Layout
from .autodl import Settings


def compile_responses(layout, responses, *, level=2, version='v1', stage=7):
    compiler=Compiler(layout,level=level,version=version,stage=stage)
    failures=[]
    for window,result in responses:
        if version=='v4':
            window=window or (0,0,len(layout.blocks),len(layout.blocks))
            if result.get('usable',result['status'] in ('ok','schema_error')) and result.get('document') is not None:
                compiler.origin=result.get('source') or ('model_partial_salvage' if result['status']=='schema_error' else 'model_first_pass')
                compiler.request_id=result.get('request_id')
                compiler.ingest(result['document'],window)
                if compiler.window_usable:
                    continue
            target=layout.bounds(window[1:3])
            failures.append(dict(status=result['status'] if result['status']!='ok' else 'unusable_document',
                                 window=window,span=target,source='unresolved_window',request_id=result.get('request_id')))
            compiler.event('request',failures[-1]['status'],dict(failures[-1]),target,status='rejected')
            continue
        if result['status']=='schema_error' and result.get('document') is not None:
            compiler.event('request','partial_schema',result.get('request_id'),status='rejected')
            compiler.ingest(result['document'],window)
            failures.append(dict(status='schema_error',window=window,request_id=result.get('request_id')))
        elif result['status']!='ok':
            failures.append(dict(status=result['status'],window=window,request_id=result.get('request_id')))
            compiler.event('request',result['status'],failures[-1],status='rejected')
        else:
            compiler.ingest(result['document'],window)
    return compiler,failures


def replay(item, responses, *, level=2, version='v1', fallback=None, rules=None, policy=None, stage=7):
    layout=Layout(item)
    compiler,failures=compile_responses(layout,responses,level=level,version=version,stage=stage)
    if version=='v4':
        if policy=='guard' and stage<=4:
            # Historical blocking control for the staged ablation only.
            from .fusion import combine
            combine(compiler,rules,'guard')
        elif policy:
            from .fusion import arbitrate
            arbitrate(compiler,rules,policy)
        if failures and fallback is not None:
            from .fusion import local_fallback
            local_fallback(compiler,fallback,failures)
    elif failures and fallback is not None:
        if fallback.get('id')!=layout.ident: raise ValueError('wrong fallback')
        return dict(deepcopy(fallback),mode='rules_fallback',failures=failures)
    if policy and version!='v4':
        from .fusion import combine
        combine(compiler,rules,policy)
    output=compiler.finish()
    if policy: output['fusion']=policy
    output.update(mode='incomplete' if failures else 'semantic_card',failures=failures)
    if version=='v4' and any(f['source']=='rules_fallback' for f in failures):
        output.update(mode='partial_rules_fallback')
    return output


def execute(client,item,*,strategy='resilient',settings=Settings(),rules=None,level=2,
            formal=False,experiment='cards46',policy=None,plan=None,fallback=None,trial=''):
    """Versioned opt-in entry. No implicit dispatch from the production workbench."""
    if strategy=='strict_legacy':
        pairs=collect(client,item,settings=settings,level=level,rules=rules,experiment=experiment,formal=True)
        return replay(item,pairs,version='v3',level=level,rules=rules,policy=policy,fallback=fallback)
    if strategy!='resilient': raise ValueError('unknown strategy')
    from .execution import RecoveryPlan,collect_resilient
    batch=collect_resilient(client,Layout(item),settings=settings,level=level,rules=rules,experiment=experiment,
                            formal=formal,plan=plan or RecoveryPlan(),trial=trial)
    result=replay(item,batch.leaves,level=level,rules=rules,version='v4',policy=policy,fallback=fallback)
    result['execution']=dict(roots=batch.roots,trace=batch.trace,stopped=batch.stopped)
    return result


def collect(client,item,*,settings=Settings(),level=2,rules=None,experiment='B',
            formal=False,max_chars=1200,context_chars=360):
    layout=Layout(item)
    calls=[]
    for window in layout.windows(max_chars,context_chars):
        result=client.extract(layout,window,level=level,rules=rules,settings=settings,
                              experiment=experiment,formal=formal,retries=0 if formal else 1)
        calls.append((window,result))
        if result['status'] in ('authentication','model_unavailable','redirect','unsafe_response'):
            break
    return calls
