"""Run-length encoding of dose bindings. A quantity owns literal rows once."""
from __future__ import annotations

from copy import deepcopy
from typing import Literal
from pydantic import Field,StrictStr

from ..semantic_card.protocol import Attribute,Strict,fingerprint
from .decode import arr,obj,string

RUNS = 'card-runs-1.0'


class Item(Strict):
    i: str = Field(min_length=1,max_length=32)
    h: str = Field(min_length=1)
    p: str = ''
    c: str = ''
    op: Literal['','加','去','減','增','換','减','换'] = ''
    why: str = ''


class Run(Strict):
    q: str = Field(min_length=1)
    v: str = ''
    m: str = ''
    rows: list[Item] = Field(min_length=1)


class RunFormula(Strict):
    id: str = Field(min_length=1,max_length=32)
    t: str = Field(min_length=1)
    kind: Literal['entry','continuation','mention'] = 'entry'
    pre: str = ''
    a: list[Attribute] = Field(default_factory=list)
    doses: list[Run]
    unresolved: list[StrictStr] = Field(default_factory=list)


class RunCards(Strict):
    formulas: list[RunFormula]
    notes: list[Attribute] = Field(default_factory=list)
    unresolved: list[StrictStr] = Field(default_factory=list)


def materialize(raw):
    """Flatten the wire format without inspecting any source text or drug name.

    The original response is retained separately. A missing declaration is never
    mapped to an absent dose. An unexpected second claim is kept as a conflict.
    """
    doc = deepcopy(raw)
    lineage = []
    for fi,formula in enumerate(arr(obj(doc).get('formulas'))):
        if not isinstance(formula,dict):
            continue
        direct = arr(formula.get('rows'))
        outer = arr(formula.get('g'))
        formula['rows'] = []
        formula['g'] = []
        for index,value in enumerate(arr(formula.pop('doses',[]))):
            run = obj(value)
            rows = [dict(obj(x)) for x in arr(run.get('rows'))]
            q = string(run.get('q'))
            shared = len(rows)>1 and q not in ('','-','!','?','~')
            if shared:
                formula['g'].append(dict(q=q,v=string(run.get('v')),m=string(run.get('m')),
                                         ids=[x.get('i') for x in rows]))
            for j,row in enumerate(rows):
                lineage.append([fi,len(formula['rows']),index,j])
                if not shared:
                    if 'd' in row:
                        row['conflicting_dose'] = row['d']
                    row['d'] = q
                    if run.get('v') and q not in ('','-','!','?','~'):
                        from ..semantic_card.layout import literal
                        if string(run['v'])!=literal(q):
                            row['conflicting_value'] = run['v']
                if set(run)-{'rows','q','v','m'}:
                    row['invalid_run_fields'] = sorted(set(run)-{'rows','q','v','m'})
                formula['rows'].append(row)
        # Preserve malformed, out-of-schema row arrays in the denominator, with a hold.
        for j,row in enumerate(direct):
            lineage.append([fi,len(formula['rows']),None,j])
            formula['rows'].append(dict(obj(row),unexpected_row=True))
        formula['g'].extend(outer)
    return doc,lineage


def adapt_response(reply):
    if not reply.get('document') or 'wire_document' in reply:
        return reply
    raw = reply['document']
    doc,links = materialize(raw)
    return dict(reply,document=doc,wire_document=raw,wire_hash=fingerprint(raw),wire_schema=RUNS,lineage=links)
