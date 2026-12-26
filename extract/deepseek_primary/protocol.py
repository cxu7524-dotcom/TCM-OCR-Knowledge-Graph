"""Single declaration of group membership. The transport stays replaceable."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
from pathlib import Path
from pydantic import Field, StrictStr

from ..semantic_card.protocol import Attribute, Strict, compact

SINGLE = 'card-members-1.0'

class Member(Strict):
    i: str = Field(min_length=1,max_length=32)
    h: str = Field(min_length=1)
    d: str = Field('',description='individual evidence, - absent, ? uncertain, ~ missing region, ! uncertain OCR; omit for grouped rows')
    p: str = ''
    c: str = ''
    op: Literal['','加','去','減','增','換','减','换'] = ''
    why: str = ''

class Quantity(Strict):
    ids: list[StrictStr] = Field(min_length=2)
    q: str = Field(min_length=1)
    v: str = Field(min_length=1)
    m: str = Field(min_length=1)

class Entry(Strict):
    id: str = Field(min_length=1,max_length=32)
    t: str = Field(min_length=1)
    kind: Literal['entry','continuation','mention'] = 'entry'
    pre: str = ''
    rows: list[Member]
    g: list[Quantity] = Field(default_factory=list)
    a: list[Attribute] = Field(default_factory=list)
    unresolved: list[StrictStr] = Field(default_factory=list)

class SingleCards(Strict):
    formulas: list[Entry]
    notes: list[Attribute] = Field(default_factory=list)
    unresolved: list[StrictStr] = Field(default_factory=list)

def prompt_text(name):
    if name == 'p1':
        from ..semantic_card.protocol import system_prompt
        return system_prompt('p1')
    if name not in {'single','primary','runs','reread','choice_review','p2_primary'}:
        raise ValueError('prompt name')
    body=Path(__file__).with_name(name+'.md').read_text('utf8').strip()
    if name in ('reread','choice_review','p2_primary'):
        from ..semantic_card.protocol import system_prompt
        body=system_prompt('p1')+'\n\n'+body
    return body

@dataclass(frozen=True)
class RequestSettings:
    model: str
    prompt: str='single'
    thinking: str='disabled'
    max_tokens: int=8192
    timeout: int=120
    temperature: int=0

    def body(self,view):
        if not (128<=self.max_tokens<=16384 and 1<=self.timeout<=120 and self.temperature==0
                and self.thinking in ('disabled','enabled')):
            raise ValueError('invalid request settings')
        if 'hints' in view:
            raise ValueError('hints forbidden')
        return dict(model=self.model,thinking={'type':self.thinking},stream=False,temperature=self.temperature,
                    max_tokens=self.max_tokens,response_format={'type':'json_object'},
                    messages=[dict(role='system',content=prompt_text(self.prompt)),
                              dict(role='user',content=compact(view))])
