"""Isolate schema failures without fabricating absent values, dose groups or relations."""
from __future__ import annotations
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
from pydantic import ValidationError

from .layout import GroundingError, CITE
from .protocol import Attribute, Cards, Formula, Ingredient, Shared, fingerprint


@dataclass
class Screened:
    document: dict = field(default_factory=lambda: {'formulas':[], 'notes':[], 'unresolved':[]})
    defects: list = field(default_factory=list)
    holds: list = field(default_factory=list)
    barriers: list = field(default_factory=list)
    usable: bool = False
    reason: str = 'no_valid_cards'

    def issue(self, path, code, obj):
        self.defects.append(dict(path=path,reason=code,sha256=fingerprint(obj)))

    def hold(self, fid, iid, name, reason, evidence='', gid=''):
        self.holds.append(dict(formula_id=fid,ingredient_id=iid,group_id=gid,field=name,
                               reason=reason,evidence=evidence))


def _list(value):
    return value if isinstance(value,list) else []


def screen(doc, layout, window=None, level=2):
    """A positive result is parseable input for the compiler, not semantic approval."""
    s=Screened()
    a,l,r,b=window or (0,0,len(layout.blocks),len(layout.blocks))
    visible=layout.bounds((a,b))
    target=layout.bounds((l,r))
    def positions(q):
        try:
            return layout.matches(q,level,visible)
        except GroundingError:
            return []
    def subset(obj,model,path):
        if not isinstance(obj,dict):
            s.issue(path,'invalid_object',obj)
            return {}
        if set(obj)-set(model.model_fields)-{'uncertainty'}:
            s.issue(path,'extra_forbidden',obj)
        return {k:v for k,v in obj.items() if k in model.model_fields}
    def notes(seq,path):
        kept=[]
        for i,note in enumerate(_list(seq)):
            p=path+[i]
            obj=subset(note,Attribute,p)
            try:
                kept.append(Attribute.model_validate(obj).model_dump())
            except ValidationError:
                s.issue(p,'invalid_note',note)
                if (isinstance(obj.get('k'),str) and obj['k'] in {'评注','方歌','引用','制法','服法'}
                        and isinstance(obj.get('q'),str) and 0<len(obj['q'])<=8192):
                    kept.append({'k':obj['k'],'q':obj['q']})
        return kept
    def unresolved(value,path):
        if value is not None and not isinstance(value,list):
            s.issue(path,'invalid_uncertainty_list',value)
            value=[value]
        kept=[]
        for i,v in enumerate(_list(value)):
            if isinstance(v,str) and 0<len(v)<=8192: kept.append(v)
            else: s.issue(path+[i],'invalid_uncertainty',v)
        return kept
    def uncertainties(seq,fid=''):
        if seq is not None and not isinstance(seq,list):
            s.issue(['uncertainty'],'invalid_uncertainty_list',seq)
            seq=[seq]
        for i,u in enumerate(_list(seq)):
            if (not isinstance(u,dict) or not all(isinstance(v,str) and len(v)<=8192 for v in u.values())
                    or not (fid or u.get('formula_id')) or not (u.get('ingredient_id') or u.get('group_id'))
                    or not u.get('field') or (fid and u.get('formula_id',fid)!=fid)):
                s.issue(['uncertainty',i],'unbound_uncertainty',u)
                continue
            s.hold(fid or u['formula_id'],u.get('ingredient_id',''),u['field'],
                   u.get('reason') or 'uncertain',u.get('evidence',''),u.get('group_id',''))
    if not isinstance(doc,dict) or not isinstance(doc.get('formulas'),list):
        s.issue(['formulas'],'mandatory_root',doc)
        return s
    subset(doc,Cards,[])
    uncertainties(doc.get('uncertainty'))
    s.document['notes']=notes(doc.get('notes'),['notes'])
    s.document['unresolved']=unresolved(doc.get('unresolved'),['unresolved'])
    counts=Counter(f['id'] for f in doc['formulas'] if isinstance(f,dict) and isinstance(f.get('id'),str))
    for ix,raw in enumerate(doc['formulas']):
        path=['formulas',ix]
        f=subset(raw,Formula,path)
        fid=f.get('id')
        if not isinstance(f.get('t'),str) or not isinstance(fid,str) or counts[fid]!=1 or not isinstance(f.get('rows'),list):
            s.issue(path,'invalid_card',raw)
            if isinstance(f.get('t'),str): s.barriers.extend(positions(f['t']))
            continue
        focus=positions(f['t'])
        if not focus:
            s.issue(path+['t'],'citation_protocol' if not all(CITE.fullmatch(t) for t in f['t'].split('|')) else 'invalid_title_evidence',f['t'])
            continue
        uncertainties(raw.get('uncertainty'),fid)
        f['a']=notes(f.get('a'),path+['a'])
        f['unresolved']=unresolved(f.get('unresolved'),path+['unresolved'])
        group_candidates=[]
        for j,group in enumerate(_list(f.get('g'))):
            p=path+['g',j]
            obj=subset(group,Shared,p)
            try:
                group_candidates.append(Shared.model_validate(obj).model_dump())
            except ValidationError:
                s.issue(p,'invalid_group',group)
                if isinstance(obj.get('i'),str): s.hold(fid,'','shared','invalid_group',gid=obj['i'])
        f['g']=group_candidates
        clean=[]
        for j,v in enumerate(f['rows']):
            p=path+['rows',j]
            obj=subset(v,Ingredient,p)
            try:
                h=Ingredient.model_validate(obj)
            except ValidationError as exc:
                s.issue(p,'invalid_ingredient',v)
                keys={e['loc'][0] for e in exc.errors(include_input=False) if e['loc']}
                if not keys or keys-{'d','c','p','why','op'} or not isinstance(obj.get('i'),str):
                    continue
                for k in sorted(keys):
                    s.hold(fid,obj['i'],k,'invalid_field')
                    obj[k]='?' if k=='d' else ''
                h=Ingredient.model_validate(obj)
            if not positions(h.h):
                s.issue(p+['h'],'citation_protocol' if not all(CITE.fullmatch(t) for t in h.h.split('|'))
                        else 'unlocated_herb',h.h)
            if isinstance(v,dict) and 'uncertainty' in v:
                # An extra warning cannot add facts. Preserve it as a narrowly scoped hold.
                local=v['uncertainty']
                for u in local if isinstance(local,list) else [local]:
                    if isinstance(u,dict) and isinstance(u.get('field'),str) and u.get('field'):
                        s.hold(fid,h.i,u['field'],'row_uncertainty')
                    elif u:
                        s.hold(fid,h.i,'composition','invalid_row_uncertainty')
            clean.append(h.model_dump())
        f['rows']=clean
        try:
            f=Formula.model_validate(f).model_dump()
        except ValidationError:
            s.issue(path,'invalid_card',raw)
            s.barriers.extend(focus)
            continue
        s.document['formulas'].append(f)
        if any(target[0]<=x<target[1] for x,y in focus):
            s.usable=True
        if any(target[0]<=x<target[1] for h in clean for x,y in positions(h['h'])):
            s.usable=True
        if any(target[0]<=x<target[1] for note in f['a'] for x,y in positions(note['q'])):
            s.usable=True
    if not doc['formulas']:
        # Empty output can be legitimate prose. The caller additionally checks for positive rule signals.
        try:
            Cards.model_validate(doc)
            s.usable=True
        except ValidationError:
            s.usable=bool(s.document['notes'])
    if s.usable:
        s.reason='partial' if s.defects else 'ok'
    elif any(v['reason']=='citation_protocol' for v in s.defects):
        s.reason='citation_protocol'
    elif s.document['formulas']:
        s.reason='no_target_evidence'
    return s
