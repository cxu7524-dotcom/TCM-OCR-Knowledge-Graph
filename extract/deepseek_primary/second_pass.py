"""Optional, metered focal reading. Call only after selecting evidence-based tickets."""
from __future__ import annotations

from ..semantic_card.execution import RecoveryPlan
from ..semantic_card.layout import Layout
from ..semantic_card.protocol import fingerprint
from .protocol import RequestSettings, prompt_text
from .requests import collect
from .risk import local_item, question, tickets


def prepare_review(item, responses, ticket, *, single=False, choices=False):
    """Derive all outbound text from a verified target. No arbitrary caller text."""
    if not any(fingerprint(t) == fingerprint(ticket) for t in tickets(item,responses,single=single)):
        raise ValueError('ticket not generated for this input and response')
    local = local_item(item,ticket)
    if len(Layout(local).raw)>1200:
        raise ValueError('oversize review context')
    mode = 'choice_review' if choices else 'reread'
    packet = question(item,ticket,choices=choices)
    return dict(mode=mode,packet=packet,item=local,prompt_hash=fingerprint(prompt_text(mode)))


def review_options(bundle, model):
    """Build transport settings for a verified packet or a sealed experiment."""
    mode = bundle['mode']
    packet = bundle['packet']
    if mode not in ('reread','choice_review') or bundle['prompt_hash']!=fingerprint(prompt_text(mode)):
        raise ValueError('unexpected review prompt')
    layout = Layout(bundle['item'])
    if len(layout.raw)>1200:
        raise ValueError('oversize review context')
    def transform(view,window):
        if window!=(0,0,len(layout.blocks),len(layout.blocks)):
            raise ValueError('the entire focal passage is required')
        for index,block in enumerate(view['blocks'],1):
            if not int(packet['start'][1:]) <= index <= int(packet['end'][1:]):
                block['scope']='context'
        return dict(view,review=packet)
    return dict(settings=RequestSettings(model=model,prompt=mode),transform=transform,
                plan=RecoveryPlan(mode='W0',depth=0,requests=2))


def execute_review(client, item, responses, ticket, *, model, choices=False,
                   single=False, trial='', formal=False, experiment='focal'):
    """Return a single review bundle for replay. No replacement on failed reads.

    Input approval, the ledger and cache belong to the injected client. The
    caller can inspect the returned usage and circuit-breaker status before
    running another ticket. No review is performed by the extraction default.
    """
    packet = prepare_review(item,responses,ticket,single=single,choices=choices)
    local = packet['item']
    run = collect(client,Layout(local),experiment=experiment,trial=trial,formal=formal,
                  **review_options(packet,model))
    return dict(key=fingerprint(packet),ticket=ticket,item=local,mode=packet['mode'],
                responses=run.leaves,trace=run.trace,stopped=run.stopped)
