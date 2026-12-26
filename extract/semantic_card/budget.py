"""Append on reservation, atomic settlement under an OS file lock. No credentials."""
from __future__ import annotations

import csv
import os
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from decimal import Decimal as D, ROUND_UP
from pathlib import Path
import tempfile
import threading
import time

FLASH='DeepSeek-V4.1-Flash-1017'
PRO='DeepSeek-V4-Pro'
RATES={FLASH:(D('2'),D('0.04'),D('8')),PRO:(D('9'),D('0.30'),D('27'))}
MAXIMUM=D(100)
FIELDS='请求编号,请求时间,实验编号,模型名称,Prompt版本,输入token,输出token,推理token,缓存情况,单次估算元,累计估算元,剩余预算元,状态,重试次数,预留上限元,耗时秒,实际返回模型,缓存键,计费依据,样本,思考,结束原因'.split(',')
_guard=threading.RLock()
CN=timezone(timedelta(hours=8))
MICRO=D('0.000001')


class BudgetStop(RuntimeError):
    pass


def money(v):
    return str(D(v).quantize(MICRO,rounding=ROUND_UP))


def peak(moment):
    t=moment.astimezone(CN)
    return t.weekday()<5 and (9<=t.hour<12 or 14<=t.hour<18)


def price(model,prompt,output,cached,start,finish):
    if not (0<=cached<=prompt and output>=0):
        raise BudgetStop('invalid_usage')
    ip,cp,op=RATES[model]
    # Include any minute in a service interval crossing a peak boundary.
    high=peak(start) or peak(finish) or any(peak(start+timedelta(minutes=t)) for t in range(1,min(1440,int((finish-start).total_seconds()/60)+1)))
    rate=1 if high else 2
    fee=((prompt-cached)*ip+cached*cp+output*op)/(1_000_000*rate)
    return D(money(fee)),('高峰' if high else '空闲')+'非会员估算'


def ceiling(model):
    # Provider lists 1000K context. Allow 1 Mi tokens each for input AND output,
    # including hidden reasoning; cache discount is never relied upon at reservation.
    ip,_,op=RATES[model]
    return D(money((ip+op)*1_048_576/1_000_000))


@contextmanager
def mutex(lock):
    with _guard,lock.open('a+b') as f:
        if not f.tell(): f.write(b'0'); f.flush()
        f.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(f.fileno(),msvcrt.LK_LOCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX)
        try: yield
        finally:
            f.seek(0)
            if os.name=='nt': msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
            else: fcntl.flock(f,fcntl.LOCK_UN)


class Ledger:
    def __init__(self,path):
        self.path=Path(path)
        self.lock=self.path.with_suffix('.lock')
        self.state=self.path.with_suffix('.state')
        self.path.parent.mkdir(exist_ok=True,parents=True)
        with mutex(self.lock):
            if not self.path.exists():
                if self.state.exists(): raise BudgetStop('missing_ledger')
                self._save([])
            self._read()

    def _read(self):
        with self.path.open(encoding='utf-8-sig',newline='') as f:
            reader=csv.DictReader(f)
            if reader.fieldnames!=FIELDS: raise BudgetStop('bad_ledger_header')
            rows=list(reader)
        if self.state.exists() and int(self.state.read_text('ascii'))>len(rows):
            raise BudgetStop('ledger_rollback')
        used=D(0)
        for idx,r in enumerate(rows,1):
            if r['请求编号']!=f'R{idx:04}' or not r['状态'] or None in r.values():
                raise BudgetStop('invalid_ledger_row')
            fee=D(r['单次估算元'] or r['预留上限元'])
            if not fee.is_finite() or not 0<=fee<=D(r['预留上限元']): raise BudgetStop('bad_amount')
            used+=fee
            if used!=D(r['累计估算元']) or MAXIMUM-used!=D(r['剩余预算元']): raise BudgetStop('inconsistent_total')
        if used>MAXIMUM: raise BudgetStop('over_budget')
        return rows,used

    def _save(self,rows):
        used=D(0)
        with tempfile.NamedTemporaryFile(dir=self.path.parent,mode='w',encoding='utf-8-sig',newline='',delete=False) as f:
            writer=csv.DictWriter(f,FIELDS)
            writer.writeheader()
            for row in rows:
                used+=D(row['单次估算元'] or row['预留上限元'])
                row.update(累计估算元=money(used),剩余预算元=money(MAXIMUM-used))
                writer.writerow(row)
            f.flush()
            os.fsync(f.fileno())
        Path(f.name).replace(self.path)
        with tempfile.NamedTemporaryFile(dir=self.path.parent,mode='w',encoding='ascii',delete=False) as f:
            f.write(str(len(rows)))
            f.flush()
            os.fsync(f.fileno())
        Path(f.name).replace(self.state)

    def total(self):
        with mutex(self.lock): return self._read()[1]

    def previous(self,key):
        with mutex(self.lock):
            return next((r for r in reversed(self._read()[0]) if r['缓存键']==key),None)

    def reserve(self,*,experiment,sample,model,prompt,thinking,key,retry=0,query=False,formal=False,
                strategy='strict_legacy',retry_of=None):
        if (model not in RATES or retry not in (0,1) or strategy not in ('strict_legacy','resilient')
                or (formal and retry and strategy=='strict_legacy')):
            raise BudgetStop('unauthorized_request')
        now=datetime.now(timezone.utc)
        limit=D(0) if query else ceiling(model)
        with mutex(self.lock):
            rows,used=self._read()
            if used+limit>MAXIMUM or (strategy=='strict_legacy' and not formal and used+limit>D(90)):
                raise BudgetStop('budget_limit')
            prior=[r for r in rows if r['缓存键']==key]
            if prior and (strategy=='resilient' or formal or prior[-1]['状态'] in ('reserved','ok') or len(prior)>retry):
                raise BudgetStop('duplicate_or_interrupted')
            if strategy=='resilient' and retry:
                parent=next((r for r in rows if r['请求编号']==retry_of),None)
                if (not parent or parent['模型名称']!=model or parent['样本']!=sample or parent['重试次数']!='0'
                        or parent['状态'] not in {'timeout','rate_limit','server_error','connection','empty','whitespace',
                                                  'invalid_json','schema_error','truncated','invalid_response','transport_error',
                                                  'unusable_document','incomplete'}):
                    raise BudgetStop('not_retryable')
            elif retry and (not prior or prior[-1]['状态'] not in ('timeout','rate_limit','server_error','connection','empty','whitespace','invalid_json','schema_error')):
                raise BudgetStop('not_retryable')
            row=dict.fromkeys(FIELDS,'')
            row.update(请求编号=f'R{len(rows)+1:04}',请求时间=now.isoformat(timespec='milliseconds'),
                       实验编号=experiment,样本=sample,模型名称=model,Prompt版本=prompt,思考=thinking,缓存键=key,
                       状态='reserved',重试次数=str(retry),预留上限元=money(limit),计费依据='发出前预占')
            self._save(rows+[row])
            return row['请求编号']

    def settle(self,rid,result):
        with mutex(self.lock):
            rows,_=self._read()
            row=next(r for r in rows if r['请求编号']==rid)
            if row['状态']!='reserved': raise BudgetStop('already_settled')
            u=result.get('usage') or {}
            p,o,c=u.get('input'),u.get('output'),u.get('cached')
            if p is not None and o is not None:
                fee,method=price(row['模型名称'],p,o,c or 0,datetime.fromisoformat(row['请求时间']),datetime.now(timezone.utc))
            elif result['status'] in ('authentication','rate_limit','model_unavailable','request_rejected','redirect') or D(row['预留上限元'])==0:
                fee,method=D(0),'列表或服务拒绝，估算零'
            else:
                fee,method=D(row['预留上限元']),'缺 usage，保留最坏占用'
            if fee>D(row['预留上限元']): raise BudgetStop('usage_exceeds_upper_bound')
            row.update(状态=result['status'],单次估算元=money(fee),计费依据=method,耗时秒=str(result.get('elapsed',0)),
                       输入token='' if p is None else str(p),输出token='' if o is None else str(o),
                       推理token=str(u['reasoning']) if u.get('reasoning') is not None else '',
                       缓存情况='未报告' if c is None else '命中 '+str(c),实际返回模型=result.get('model',''),
                       结束原因=result.get('finish',''))
            self._save(rows)
            return fee
