"""Idempotent attempt records. The provider is responsible for scrubbing the transport result."""
from __future__ import annotations

import re
from time import perf_counter

from .budget import BudgetStop
from .protocol import compact, fingerprint, parse


def _load(path,identity):
    try:
        entry=parse(path.read_bytes())
        if (entry['identity']==identity and entry['checksum']==fingerprint(entry['result'])
                and entry['result']['cache_key']==fingerprint(identity)):
            return entry
    except (OSError,ValueError,RecursionError,KeyError,TypeError):
        pass
    return None


def attempt(client, *, identity, settings, payload, experiment, sample, formal, retry_of, assess):
    """Commit a receipt before settlement. A missing post-send receipt is never a free retry."""
    if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',s) for s in (sample,experiment)):
        raise ValueError('unsafe ledger label')
    key=fingerprint(identity)
    main=client.cache/(key+'.json')
    receipt=client.cache/(key+'.receipt.json')
    def unavailable(code,rid=None):
        return dict(cache_key=key,request_id=rid,status=code,state='uncertain',cache_hit=True,
                    usable=False,reason=code,elapsed=0)
    previous=client.ledger.previous(key)
    if previous:
        data=_load(receipt,identity) or _load(main,identity)
        rid=previous['请求编号']
        if not data or data['result'].get('request_id')!=rid:
            return unavailable('missing_or_corrupt_receipt',rid)
        result=data['result']
        if previous['状态']=='reserved':
            try:
                client.ledger.settle(rid,result)
            except BudgetStop as exc:
                if str(exc)!='already_settled': raise
        elif previous['状态']!=result['status']:
            return unavailable('ledger_mismatch',rid)
        if _load(main,identity)!=data: client._persist(main,data)
        if _load(receipt,identity)!=data: client._persist(receipt,data)
        return dict(result,cache_hit=True)
    if receipt.exists() or main.exists():
        return unavailable('orphan_receipt')
    if client.offline:
        return unavailable('offline_cache_miss')
    try:
        rid=client.ledger.reserve(experiment=experiment,sample=sample,model=settings.model,prompt=settings.prompt,
                thinking=settings.thinking,key=key,retry=int(bool(retry_of)),query=False,
                formal=formal,strategy='resilient',retry_of=retry_of)
    except BudgetStop as exc:
        if str(exc)=='budget_limit':
            return dict(unavailable('budget_limit'),state='budget_stop',cache_hit=False)
        if str(exc)=='duplicate_or_interrupted':
            return dict(unavailable('in_flight'),state='in_flight')
        raise
    start=perf_counter()
    try:
        response=client.transport(payload,settings.timeout)
    except TimeoutError:
        response={'status':'timeout'}
    except ConnectionError:
        response={'status':'connection'}
    except Exception:
        response={'status':'transport_error'}
    elapsed=round(perf_counter()-start,4)
    result=assess(response)
    result.update(cache_key=key,request_id=rid,settings=settings.__dict__,experiment=experiment,
                  sample=sample,cache_hit=False,elapsed=elapsed)
    envelope=dict(identity=identity,result=result,checksum=fingerprint(result))
    client._persist(receipt,envelope)
    client.ledger.settle(rid,result)
    client._persist(main,envelope)
    return result
