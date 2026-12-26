"""One usage journal per opt-in task. Never opens a historical fee ledger."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import time

from ..semantic_card.autodl import BASE, Client, http_once
from ..semantic_card.budget import BudgetStop, mutex
from ..semantic_card.protocol import fingerprint, parse


class UsageJournal:
    """Reserve a request ID, not money. Missing receipts stay reserved."""

    def __init__(self, client, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError('positive task request limit required')
        self.client, self.limit = client, limit
        self.path = client.cache / 'usage.json'
        self.lock = client.cache / 'usage.lock'
        with mutex(self.lock):
            if not self.path.exists():
                if any(p.name != self.lock.name for p in client.cache.iterdir()):
                    raise BudgetStop('missing_task_journal')
                self._save([])
            self._read()

    def _read(self):
        data = parse(self.path.read_bytes())
        rows = data['requests']
        if (data['limit'] != self.limit or data['checksum'] != fingerprint([self.limit,rows])
                or len(rows)>self.limit or len({r['key'] for r in rows}) != len(rows)):
            raise BudgetStop('invalid_task_journal')
        return rows

    def _save(self, rows):
        self.client._persist(self.path,dict(limit=self.limit,requests=rows,
                                          checksum=fingerprint([self.limit,rows])))

    def previous(self, key):
        with mutex(self.lock):
            return next((row for row in self._read() if row['key']==key), None)

    def reserve(self, *, key, sample, model, prompt, experiment, thinking, retry_of=None, **_):
        with mutex(self.lock):
            rows = self._read()
            if any(r['key']==key for r in rows):
                raise BudgetStop('duplicate_or_interrupted')
            if len(rows) >= self.limit:
                raise BudgetStop('task_request_limit')
            rid = f'P55-{len(rows)+1:04}'
            rows.append(dict(请求编号=rid,状态='reserved',key=key,model=model,sample=sample,
                             prompt=prompt,thinking=thinking,experiment=experiment,retry_of=retry_of,
                             started=datetime.now(timezone.utc).isoformat(),usage=None))
            self._save(rows)
            return rid

    def settle(self, rid, result):
        with mutex(self.lock):
            rows = self._read()
            row = next(r for r in rows if r['请求编号']==rid)
            if row['状态']!='reserved':
                raise BudgetStop('already_settled')
            if result.get('cache_key') != row['key'] or result.get('request_id') != rid:
                raise BudgetStop('ledger_mismatch')
            usage = result.get('usage') or {}
            row.update(状态=result['status'],state=result.get('state'),elapsed=result.get('elapsed'),
                       usage={k:usage.get(k) for k in ('input','output','cached','reasoning')},
                       finished=datetime.now(timezone.utc).isoformat())
            self._save(rows)


class PrimaryClient(Client):
    """Use with execute/collect only. Opt in to sending and set a persistent task cap."""

    def __init__(self, cache, *, request_limit, offline=True, transport=http_once,
                 origin=BASE, sleeper=time.sleep):
        if not origin or (transport is http_once) != (origin==BASE):
            raise ValueError('invalid transport origin')
        self.cache = Path(cache)
        self.cache.mkdir(exist_ok=True, parents=True)
        self.offline, self.transport, self.origin = offline, transport, origin
        self.sleep = sleeper
        self.ledger = UsageJournal(self,request_limit)

    def _persist(self, path, value):
        # Retry only a Windows sharing violation, never the request producer.
        for index in range(5):
            try:
                return super()._persist(path,value)
            except PermissionError as exc:
                if index==4 or getattr(exc,'winerror',None) not in (5,32,33):
                    raise
                time.sleep(0.02 * (index+1))

    def _send(self, *args, **kwargs):
        raise RuntimeError('use the journaled execute or collect entry point')
