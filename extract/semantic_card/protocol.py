"""Transport only. The domain objects live in extract.formula_card_extraction."""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictStr, ValidationError

SCHEMA_VERSION = 'card-3.0'
INPUT_VERSION = 'clean-layout-1.1'


class Strict(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid', str_max_length=8192)


class Ingredient(Strict):
    i: str = Field(min_length=1, max_length=32, description='temporary id inside this formula')
    h: str = Field(min_length=1, description='literal herb evidence')
    d: str = Field(min_length=1, description='dose evidence, @group, - for absent, ? for unresolved')
    p: str = Field('', description='processing evidence')
    c: str = Field('', description='condition evidence')
    op: Literal['','加','去','減','增','換','减','换'] = ''
    why: str = ''


class Shared(Strict):
    i: str = Field(min_length=1, max_length=32)
    q: str = Field(min_length=1, description='entire scope + dose in source')
    v: str = Field(min_length=1, description='literal dose value')
    m: str = Field(min_length=1, description='scope marker')
    ids: list[str] = Field(min_length=2)


class Attribute(Strict):
    k: Literal['主治','功效','别名','方歌','评注','引用','制法','服法','禁忌','其他']
    q: str = Field(min_length=1, description='full passage evidence')
    atoms: list[StrictStr] = Field(default_factory=list, description='literal phrases within q')


class Formula(Strict):
    id: str = Field(min_length=1, max_length=32)
    t: str = Field(min_length=1, description='title evidence')
    kind: Literal['entry','continuation','mention'] = 'entry'
    pre: str = Field('', description='earlier card id or previous title evidence')
    a: list[Attribute] = Field(default_factory=list)
    rows: list[Ingredient] = Field(description='ordered members, owner inherited from id, c/op implies modified')
    g: list[Shared] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


class Cards(Strict):
    formulas: list[Formula]
    notes: list[Attribute] = Field(default_factory=list)
    unresolved: list[str] = Field(default_factory=list)


def system_prompt(version='p1'):
    if version not in ('p1','p2','p3','p4'):
        raise ValueError('unknown prompt')
    return Path(__file__).with_name(version+'.md').read_text('utf8').replace('\r\n','\n').strip()


def compact(value):
    return json.dumps(value,ensure_ascii=False,separators=(',',':'),sort_keys=True,allow_nan=False)


def fingerprint(value):
    return sha256(compact(value).encode('utf8')).hexdigest()


def unique(pairs):
    d={}
    for k,v in pairs:
        if k in d:
            raise ValueError('duplicate_json_key')
        d[k]=v
    return d


def no_constant(v):
    raise ValueError('invalid_number')


def finite(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError('invalid_number')
    return value


def parse(s):
    return json.loads(s,object_pairs_hook=unique,parse_constant=no_constant,parse_float=finite)


def summary(s):
    data = s.encode('utf8','surrogatepass') if isinstance(s,str) else b''
    return dict(chars=len(s) if isinstance(s,str) else 0, bytes=len(data),
                sha256=sha256(data).hexdigest())


def _safe_depth(s):
    depth = 0
    escaped = quoted = False
    for i, char in enumerate(s):
        if escaped:
            escaped = False
        elif quoted and char == '\\':
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif not quoted:
            if char in '[{':
                depth += 1
                if depth > 64:
                    return i
            elif char in ']}':
                depth -= 1
    return None


def inspect_content(s):
    """Strict JSON, including overflow and duplicate names. No failed payload logging."""
    info = summary(s)
    def result(status, reason, doc=None, **fields):
        return status,doc,dict(info,reason=reason,**fields)
    if not isinstance(s,str) or not s:
        return result('empty','empty')
    if not s.strip():
        return result('whitespace','whitespace')
    if info['bytes'] > 2_097_152:
        return result('invalid_json','oversize')
    pos = _safe_depth(s)
    if pos is not None:
        return result('invalid_json','excessive_depth',position=pos)
    try:
        obj=parse(s)
        compact(obj).encode('utf8')
    except json.JSONDecodeError as exc:
        return result('invalid_json','syntax',position=exc.pos,line=exc.lineno,column=exc.colno)
    except UnicodeError:
        return result('invalid_json','invalid_unicode')
    except RecursionError:
        return result('invalid_json','excessive_depth')
    except ValueError as exc:
        name=str(exc)
        return result('invalid_json',name if name in ('duplicate_json_key','invalid_number') else 'invalid_number')
    try:
        Cards.model_validate(obj)
    except ValidationError as exc:
        known = set().union(*(set(cls.model_fields) for cls in (Cards, Formula, Ingredient, Shared, Attribute)))
        fields = [dict(type=e['type'],path=[p if isinstance(p,int) or p in known else '*' for p in e['loc']])
                  for e in exc.errors(include_input=False,include_context=False,include_url=False)[:40]]
        return result('schema_error','schema',obj,errors=exc.error_count(),schema=fields)
    return result('ok','ok',obj)


def parse_content(s):
    return inspect_content(s)[:2]
