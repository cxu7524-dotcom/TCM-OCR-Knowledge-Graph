"""Metered AutoDL transport. This client never persists HTTP headers, errors or reasoning."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import socket
import tempfile
import time
from urllib import error, request

from extract.llm_local import _NoRedirect
from .budget import BudgetStop, Ledger, FLASH, PRO, RATES
from .protocol import Cards, SCHEMA_VERSION, INPUT_VERSION, compact, fingerprint, inspect_content, summary, system_prompt, parse

BASE='https://www.autodl.art/api/v1'
RETRY={'rate_limit','timeout','connection','server_error','empty','whitespace','invalid_json','schema_error'}


def usage_of(data):
    if not isinstance(data,dict): return {}
    def number(v):
        return v if type(v) is int and 0<=v<=1_048_576 else None
    def nested(name,key):
        return number((data.get(name) or {}).get(key)) if isinstance(data.get(name),dict) else None
    p=number(data.get('prompt_tokens'))
    o=number(data.get('completion_tokens'))
    c=number(data.get('prompt_cache_hit_tokens'))
    if c is None: c=nested('prompt_tokens_details','cached_tokens')
    if p is None or (c is not None and c>p): c=None
    r=nested('completion_tokens_details','reasoning_tokens')
    if r is None: r=number(data.get('reasoning_tokens'))
    return dict(input=p,output=o,cached=c,reasoning=r)


def response(data,secret='',query=False):
    if not isinstance(data,dict): return dict(status='invalid_response')
    if query:
        allowed={m.get('id') for m in data.get('data',[]) if isinstance(m,dict) and isinstance(m.get('id'),str)}
        ids=sorted(set(RATES).intersection(allowed))
        return dict(status='ok' if ids else 'model_unavailable',models=ids)
    result=dict(status='invalid_response',usage=usage_of(data.get('usage')))
    model=data.get('model','')
    if isinstance(model,str) and re.fullmatch(r'[A-Za-z0-9._:/-]{1,96}',model) and not (secret and secret in model):
        result['model']=model
    try:
        choice=data['choices'][0]
        finish=choice['finish_reason']
        if finish not in ('stop','length','content_filter','insufficient_system_resource','tool_calls'):
            return result
        result['finish']=finish
        if finish!='stop':
            result['status']='truncated' if finish=='length' else 'incomplete'
            result['diagnostic']=dict(summary((choice.get('message') or {}).get('content')),reason=result['status'])
            return result
        content=choice['message'].get('content')
        if isinstance(content,str) and ((secret and secret in content) or re.search(
                r'(?i)(?:reasoning_content|<think>|authorization\s*[:=]|bearer\s+[A-Za-z0-9])',content)):
            result['status']='unsafe_response'
            return result
        status,doc,result['diagnostic']=inspect_content(content)
        result['status']=status
        if doc is not None:
            canonical=compact(doc)
            if (secret and secret in canonical) or re.search(r'(?i)(?:reasoning_content|<think>|authorization\s*[:=]|bearer\s+[A-Za-z0-9])',canonical):
                result['status']='unsafe_response'
            else:
                result['document']=doc
    except (TypeError,KeyError,IndexError,AttributeError,RecursionError,ValueError):
        pass
    return result


def http_once(payload, timeout):
    """An exact origin with no proxy, no redirect, no body or exception logging."""
    secret=os.environ.get('TCM_LLM_API_KEY','').strip()
    if not secret or os.environ.get('TCM_LLM_BASE_URL')!=BASE or os.environ.get('TCM_LLM_BACKEND')!='cloud':
        raise BudgetStop('configuration')
    path='/models' if payload is None else '/chat/completions'
    if payload is not None and secret in payload.decode('utf8'): raise BudgetStop('sensitive_request')
    req=request.Request(BASE+path,data=payload,method='GET' if payload is None else 'POST')
    req.add_unredirected_header('Authorization','Bearer '+secret)
    req.add_header('Content-Type','application/json')
    http=request.build_opener(request.ProxyHandler({}),_NoRedirect())
    try:
        with http.open(req,timeout=timeout) as resp:
            if resp.geturl()!=BASE+path: return dict(status='redirect')
            blob=resp.read(4*1024*1024+1)
            if len(blob)>4*1024*1024:
                return dict(http=resp.status,status='invalid_response',diagnostic={'reason':'oversize'})
            try:
                data=parse(blob)
            except (ValueError,UnicodeError,RecursionError) as exc:
                return dict(http=resp.status,status='invalid_response',
                            diagnostic=dict(reason='envelope',position=getattr(exc,'pos',None),bytes=len(blob)))
            return dict(http=resp.status,**response(data,secret,query=payload is None))
    except error.HTTPError as exc:
        s=exc.code
        category=('redirect' if 300<=s<400 else 'authentication' if s in (401,403) else
                  'model_unavailable' if s==404 else 'rate_limit' if s==429 else
                  'server_error' if s>=500 else 'request_rejected')
        exc.close()
        return dict(http=s,status=category)
    except (socket.timeout,TimeoutError):
        return dict(status='timeout')
    except error.URLError as exc:
        return dict(status='timeout' if isinstance(exc.reason,TimeoutError) else 'connection')
    except (OSError,ConnectionError):
        return dict(status='connection')
    except (ValueError,UnicodeError,RecursionError):
        return dict(status='invalid_response')


@dataclass(frozen=True)
class Settings:
    model: str=FLASH
    thinking: str='disabled'
    prompt: str='p1'
    max_tokens: int=8192
    timeout: int=120
    temperature: float=0

    def body(self,view):
        if self.model not in RATES or self.thinking not in ('enabled','disabled') or self.temperature!=0:
            raise ValueError('invalid parameters')
        if not 128<=self.max_tokens<=32768 or not 1<=self.timeout<=360:
            raise ValueError('unbounded request')
        return dict(model=self.model,thinking={'type':self.thinking},stream=False,
                    temperature=self.temperature,max_tokens=self.max_tokens,response_format={'type':'json_object'},
                    messages=[dict(role='system',content=system_prompt(self.prompt)),dict(role='user',content=compact(view))])


class Client:
    origin=BASE

    def __init__(self,ledger,cache,transport=http_once,*,offline=False,sleeper=time.sleep):
        self.ledger=Ledger(ledger)
        self.cache=Path(cache)
        self.cache.mkdir(exist_ok=True,parents=True)
        self.transport=transport
        self.offline=offline
        self.sleep=sleeper

    def models(self):
        return self._send(None, Settings(), 'A00','models', {'origin':BASE,'op':'models-v1'},False,0)

    def prepare(self,settings,view):
        """Produce one bounded AutoDL request. Retry and recovery are orchestrator decisions."""
        payload=compact(settings.body(view)).encode('utf8')
        if len(payload)>180000 or re.search(rb'(?i)(?:[a-z]:[\\/]|file://|https?://|bearer |api_key|/users/)',payload):
            raise ValueError('oversize' if len(payload)>180000 else 'unsafe_payload')
        if self.transport is http_once and not self.offline:
            secret=os.environ.get('TCM_LLM_API_KEY','').strip()
            if (not secret or os.environ.get('TCM_LLM_BASE_URL')!=BASE or
                    os.environ.get('TCM_LLM_BACKEND')!='cloud' or secret in payload.decode('utf8')):
                raise BudgetStop('configuration')
        return payload

    def extract(self,layout,window=None,*,rules=None,level=2,settings=Settings(),experiment='B',
                formal=False,retries=1):
        if retries not in (0,1) or formal and retries: raise ValueError('invalid retry policy')
        view=layout.wire(window,level)
        if rules is not None:
            if level!=2 or rules['id']!=layout.ident: raise ValueError('unpaired rule context')
            view['hints']=layout.hints(rules,window)
        body=settings.body(view)
        identity=dict(text=layout.text_hash,layout=layout.layout_hash,view=fingerprint(view),
                      prompt=settings.prompt,protocol=INPUT_VERSION,schema=SCHEMA_VERSION,
                      schema_hash=fingerprint(Cards.model_json_schema()),level=level,origin=BASE,
                      body=fingerprint(body),timeout=settings.timeout)
        return self._send(body,settings,experiment,layout.ident,identity,formal,retries)

    def _persist(self,path,value):
        with tempfile.NamedTemporaryFile(dir=self.cache,delete=False,mode='w',encoding='utf8') as f:
            f.write(compact(value))
            f.flush()
            os.fsync(f.fileno())
        Path(f.name).replace(path)

    def _send(self,body,settings,experiment,sample,identity,formal,retries):
        if not all(re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}',s) for s in (experiment,sample)):
            raise ValueError('unsafe cache label')
        key=fingerprint(identity)
        cache=self.cache/(key+'.json')
        if cache.exists():
            entry=json.loads(cache.read_text('utf8'))
            if entry.get('identity')!=identity or entry.get('checksum')!=fingerprint(entry['result']):
                raise BudgetStop('corrupt_cache')
            return dict(entry['result'],cache_hit=True)
        if self.offline: raise BudgetStop('offline_cache_miss')
        payload=compact(body).encode('utf8') if body else None
        if payload and (len(payload)>180000 or re.search(rb'(?i)(?:[a-z]:[\\/]|file://|https?://|bearer |api_key|/users/)',payload)):
            raise ValueError('invalid payload or size')
        if self.transport is http_once and (not os.environ.get('TCM_LLM_API_KEY','').strip() or
                os.environ.get('TCM_LLM_BASE_URL')!=BASE or os.environ.get('TCM_LLM_BACKEND')!='cloud'):
            raise BudgetStop('configuration')
        for attempt in range(retries+1):
            rid=self.ledger.reserve(experiment=experiment,sample=sample,model=settings.model,prompt=settings.prompt,
                                    thinking=settings.thinking,key=key,retry=attempt,query=body is None,formal=formal)
            start=time.perf_counter()
            try:
                result=self.transport(payload,settings.timeout)
            except Exception:
                result={'status':'transport_error'}
            result.update(elapsed=round(time.perf_counter()-start,4),request_id=rid,cache_key=key,
                          settings=settings.__dict__,experiment=experiment,sample=sample,cache_hit=False)
            retry=result['status'] in RETRY and attempt<retries
            target=self.cache/(key+'.'+rid+'.json') if retry else cache
            self._persist(target,dict(identity=identity,result=result,checksum=fingerprint(result)))
            self.ledger.settle(rid,result)
            if not retry: return result
            self.sleep(2**(attempt+1))
        raise RuntimeError('unreachable')
