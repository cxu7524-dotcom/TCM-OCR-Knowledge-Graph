"""Compile card-3 candidates to the same domain records as the v2 adapter.

Coordinates in this module always refer to the unnormalized whole excerpt.
No dictionary lookup is used to decide whether a herb can exist.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import re

from app.schemas import source_hash_of
from extract.formula_card_extraction import FormulaInstanceRecord, FormulaAttributeRecord, SharedHerbRecord
from extract.llm_validate import is_administration_dose_context, is_pronoun_formula_name
from ocr.normalize import normalize_text
from .layout import GroundingError, single, ranges, literal
from .projection import project, span, expand
from .protocol import Cards, Shared, Ingredient, Attribute, fingerprint

DOSE=re.compile(r'等[分份]|[半一二三四五六七八九十百千萬万兩两廿卅零〇壹貳參肆伍陸捌拾\d]+(?:斤|兩|两|錢|钱|分|釐|厘|毫|銖|铢|枚|粒|個|个|只|隻|片|升|合|盞|盏|撮|寸|尺|條|条|莖|茎|根|具|對|对|朵|文|簇|碗|丸|握|字|錠|盅|勺|箇|顆|颗|分半|錢半)')
MODIFY=re.compile(r'加|去|增|減|减|換|换')
PREP=re.compile(r'每服|每用|每次|共[為爲为]末|[右上][為爲为]細?末|[右上]件|[右上]藥|水煎服|煎湯服|水[一二三四五六七八九十]+[鍾盞碗钟盏]煎')
COMMENT=re.compile(r'歌曰|方歌|[氏師师]曰|[愚謹谨]按|引方|方[見见]|另用|經曰|論曰')
GROUP_MARKER=re.compile(r'各|俱|等分|等份|並|并|前三味|以上|已上|均')
NOTE_KINDS={'评注','引用','制法','服法','方歌'}
NO_SOURCE={'invalid_segment','invalid_block','invalid_occurrence','quote_absent','wrong_location',
           'citation_format','discontinuous_or_reversed','not_visible','atom_absent','value_not_in_group'}
REJECT=NO_SOURCE|{'schema','duplicate_id','dangling_reference','invalid_continuation','invalid_group_id',
                 'invalid_owner','duplicate_group','invalid_kind','missing_condition'}


def intersects(a,b):
    return a[0]<b[1] and b[0]<a[1]


def as_tuple(x):
    return tuple(x) if x else None


class Compiler:
    def __init__(self,layout,*,level=2,version='v1',stage=7):
        if version not in ('v1','v2','v3','v4') or not 1<=stage<=7:
            raise ValueError('unsupported validation version')
        self.l=layout
        self.stage=stage if version=='v4' else 0
        self.modern=version in ('v3','v4')
        self.origin='model_first_pass'
        self.request_id=None
        self.holds=[]
        self.barriers=set()
        self.group_claims=[]
        self.window_usable=True
        self.windows=[]
        self.anchors=defaultdict(set)
        self.owned_titles=set()
        self.raw=layout.raw
        self.level=level
        self.version=version
        self.audit=[]
        self.located=[]
        self.proofs=[]
        self.titles={}
        self.aux=defaultdict(list)
        self.meta={}
        self.herbs=[]
        self.invalid_titles=set()
        self.amendments=[]
        self._window_id=0
        self.visible=(0,len(self.raw))
        self.target=self.visible

    def event(self,kind,reason,candidate,where=None,*,status=None,field='',owner=None):
        if not status: status='rejected' if reason in REJECT else 'review'
        self.audit.append(dict(window=self._window_id,kind=kind,status=status,reason=reason,
                               field=field,at=where,owner=owner,candidate=candidate))

    def matches(self,q,field):
        ev=dict(window=self._window_id,quote=q,field=field,matches=[])
        self.proofs.append(ev)
        try:
            ev['matches']=self.l.matches(q,self.level,self.visible)
            ev['status']='located' if len(ev['matches'])==1 else 'multiple'
            return ev['matches']
        except GroundingError as ex:
            ev['status']=ex.reason
            raise

    def one(self,q,field,lo=0,hi=None):
        hits=self.matches(q,field)
        ev=self.proofs[-1]
        try:
            pick=single(hits,lo,hi)
        except GroundingError as exc:
            ev['status']=exc.reason
            raise
        ev.update(selected=pick,status='located')
        return pick

    def text(self,ab):
        return self.raw[slice(*ab)] if ab else ''

    def dose_form(self,value):
        if self.modern:
            if re.fullmatch(r'(?:少[許许]|些[許许]|[錢钱兩两斤分]半|等[分份])',value):return True
            # Consume the entire printed amount, including compounds such as 一兩二錢半.
            at=0
            while at<len(value):
                m=DOSE.match(value,at)
                if not m:return False
                at=m.end()
                if value[at:]=='半':return True
            return at>0
        return bool(DOSE.search(value) or (self.version!='v1' and
                    re.fullmatch(r'(?:少[許许]|些[許许]|[錢钱兩两斤分]半)',value)))

    def title(self,card):
        choices=self.matches(card.t,'title')
        if len(choices)>1:
            lead={b['offset'] for b in self.l.blocks}
            headings=[ab for ab in choices if ab[0] in lead]
            if headings: choices=headings
        pos=single(choices)
        self.proofs[-1].update(selected=pos,status='located')
        if card.kind=='mention': raise GroundingError('mention_only')
        if card.kind=='entry' and card.pre: raise GroundingError('invalid_continuation')
        if is_pronoun_formula_name(self.text(pos)): raise GroundingError('pronoun')
        if self.modern and re.search(r'每(?:服|用)[一二三四五六七八九十百兩两半]{0,5}$',
                self.raw[max(self.visible[0],pos[0]-8):pos[0]]) and re.match(
                r'[一二三四五六七八九十百兩两半]{0,5}(?:丸|錢|分|錠|粒).{0,12}(?:湯|汤|水|酒)(?:送|調|调)?下',
                self.raw[pos[0]:min(self.visible[1],pos[1]+3)]):
            raise GroundingError('serving_as_title')
        if re.search(r'(?:一名|又名|名曰|別名|方見|引方|另用|或用|如服|又用|方曰|參見)$',
                     self.raw[max(0,pos[0]-4):pos[0]]):
            raise GroundingError('reference_title')
        return pos

    def notes(self,items,owner,lo,hi):
        banned=[]
        attrs=[]
        for a in items:
            try:
                region=self.one(a.q,'attribute_context',lo,hi)
            except GroundingError as exc:
                self.event('attribute',exc.reason,a.model_dump(),field='q',owner=owner)
                continue
            if a.k in NOTE_KINDS:
                banned.append((region,a.k))
            if owner and a.k in ('主治','功效','别名','禁忌'):
                cursor=region[0]
                for phrase in (a.atoms or [self.text(region)]):
                    if not phrase:
                        self.event('attribute','atom_absent',a.model_dump(),owner=owner)
                        continue
                    options=list(ranges(self.raw,phrase,cursor,region[1]))
                    if len(options)!=1:
                        why='atom_absent' if not options else 'ambiguous'
                        self.event('attribute',why,phrase,region,field='atoms',owner=owner)
                        continue
                    hit=options[0]
                    cursor=hit[1]
                    attrs.append((a.k,hit,region))
            else:
                self.event('passage','source_verified',a.model_dump(),region,status='confirmed',owner=owner)
                if owner:
                    self.aux[self.titles[owner].entry_id].append(dict(kind=a.k,value=self.text(region),
                                                               evidence=expand(span(self.l,region))))
        return banned,attrs

    def boundaries(self,title,stop,banned):
        for b in self.l.blocks:
            off=b['offset']
            if not title[0]<=off<stop: continue
            if off==title[0] and len(b['segments'])>=3:
                first,*tail=b['segments']
                if (off+first[3]==title[1] and first[1]=='large' and
                    tail[0][1]=='dual_right' and tail[1][1]=='dual_left' and
                    min(tail[0][3]-tail[0][2],tail[1][3]-tail[1][2])>=4):
                    end=tail[1][3]
                    for part in tail[2:]:
                        if not part[1].startswith('dual_'): break
                        end=part[3]
                    banned.append(((title[1],off+end),'方歌'))
        for match in COMMENT.finditer(self.raw,title[1],stop):
            if any(a<=match.start()<z for (a,z),_ in banned):
                continue
            banned.append(((match.start(),stop),'评注或引用'))
        return banned

    def rows(self,card,title,stop,banned):
        record=self.titles[title]
        eid=record.entry_id
        ids=Counter(x.i for x in card.rows)
        groups=Counter(g.i for g in card.g)
        members=defaultdict(list)
        positions={}
        candidates={}
        for index,h in enumerate(card.rows):
            info=dict(window=self._window_id,owner=title,index=index,raw=h.model_dump(),
                      h=None,p=None,d=None,c=None,g=None,issues=[],stage='raw')
            self.located.append(info)
            candidates[index]=info
            if h.d.startswith('@'): members[h.d[1:]].append(h.i)
            if ids[h.i]>1:
                info['issues'].append('duplicate_id')
                self.event('ingredient','duplicate_id',h.model_dump(),owner=title)
                continue
            try:
                possible=self.matches(h.h,'herb')
                info['matches']=possible
                in_entry=[v for v in possible if title[1]<=v[0]<v[1]<=stop]
                free=[v for v in in_entry if not any(intersects(v,ab) for ab,k in banned)]
                pos=single(free or in_entry or possible)
                info['h']=positions[index]=pos
                info['stage']='located'
                self.proofs[-1].update(selected=pos,status='located')
            except GroundingError as exc:
                info['issues'].append(exc.reason)
                self.event('ingredient',exc.reason,h.model_dump(),field='h',owner=title)
        ordered=sorted(positions.items(),key=lambda e:e[1])
        limits={}
        for k,(idx,pos) in enumerate(ordered):
            prev=ordered[k-1][1][1] if k else title[1]
            nxt=ordered[k+1][1][0] if k+1<len(ordered) else stop
            limits[idx]=(max(title[1],prev),min(nxt,stop))
            if prev>pos[0] or nxt<pos[1]:
                candidates[idx]['issues'].append('overlap_or_owner')
        for i,h in enumerate(card.rows):
            info=candidates[i]
            if not info['h']: continue
            pos=info['h']
            prev,nxt=limits[i]
            if not (title[1]<=pos[0]<pos[1]<=stop): info['issues'].append('wrong_owner')
            for ab,typ in banned:
                if intersects(ab,pos): info['issues'].append('passage_'+typ)
            if h.why: info['issues'].append('model_uncertain')
            if h.c:
                try:
                    info['c']=self.one(h.c,'condition',title[1],pos[0])
                    context=self.raw[info['c'][0]:pos[0]]
                    if self.modern and h.op in ('','加') and '加' not in context:
                        info['issues'].append('unverified_addition')
                    if not MODIFY.search(context) or len(context)>120: info['issues'].append('condition_scope')
                except GroundingError as exc: info['issues'].append(('c:' if self.stage>=4 else '')+exc.reason)
            elif h.op:
                info['issues'].append('missing_condition')
            if h.op and h.op!='加':
                info['issues'].append('non_addition_operation')
            if not h.c and re.search(r'(若|如|或)[^加去減]{1,10}(?:加|去|減)$',self.raw[max(title[1],pos[0]-16):pos[0]]):
                info['issues'].append('conditional_as_base')
            if not h.c and any(not any(a<=m.start()<z and typ=='方歌' for (a,z),typ in banned)
                               for m in PREP.finditer(self.raw,title[1],pos[0])):
                info['issues'].append('preparation_as_base')
            if is_administration_dose_context(self.raw,pos[0],pos[1]): info['issues'].append('administration_as_base')
            if h.p:
                try:
                    p=info['p']=self.one(h.p,'processing',prev,nxt)
                    if intersects(p,pos) or (p[1]<pos[0] and p[1]!=pos[0]) or PREP.search(self.text(p)):
                        info['issues'].append('processing_scope')
                    if self.stage>=4 and (self.dose_form(self.text(p)) or COMMENT.search(self.text(p))
                              or any(intersects(p,b) for b,k in banned)
                              or re.fullmatch(r'(?:以[上前]|已上)?[各俱均].+',self.text(p))):
                        info['issues'].append('processing_scope')
                except GroundingError as exc: info['issues'].append(('p:' if self.stage>=4 else '')+exc.reason)
            if h.d.startswith('@'): continue
            if h.d=='?':
                info['issues'].append('unknown_dose')
            elif h.d=='-':
                tail=self.raw[pos[1]:nxt]
                tail=PREP.split(tail,1)[0]
                if (DOSE.search(tail) or GROUP_MARKER.search(tail) or
                        (self.modern and re.match(r'少[許许]|些[許许]|[錢钱兩两斤分]半',tail))):
                    info['issues'].append('unexplained_dose')
            else:
                try:
                    d=info['d']=self.one(h.d,'dose',pos[1],nxt)
                    value=self.text(d)
                    conditional_amount=(self.modern and h.c and value in ('等分','等份') and
                                        d[0]==pos[1] and info['c'] and '加' in self.raw[info['c'][1]:pos[0]])
                    if not self.dose_form(value) or (GROUP_MARKER.search(value) and not conditional_amount):
                        info['issues'].append('dose_form')
                    if is_administration_dose_context(self.raw,*d) or PREP.search(self.raw,pos[1],d[0]):
                        info['issues'].append('administration_dose')
                    if any(intersects(ab,d) for ab,k in banned): info['issues'].append('dose_in_note')
                    if info['p'] and intersects(d,info['p']): info['issues'].append('processing_dose_overlap')
                except GroundingError as exc: info['issues'].append(('d:' if self.stage>=4 else '')+exc.reason)
        for g in card.g:
            idx=[k for k,h in enumerate(card.rows) if h.i in g.ids or h.d=='@'+g.i]
            problem=''
            try:
                if groups[g.i]!=1: raise GroundingError('duplicate_group')
                if any(ids.get(s)!=1 for s in g.ids): raise GroundingError('dangling_reference')
                if (len(set(g.ids))!=len(g.ids) or members[g.i]!=g.ids or not idx or
                        idx!=list(range(idx[0],idx[-1]+1)) or len(idx)!=len(g.ids)):
                    raise GroundingError('group_members')
                if any(k not in positions for k in idx): raise GroundingError('member_unlocated')
                if len({candidates[k]['c'] for k in idx})>1: raise GroundingError('mixed_conditions')
                last=max(idx,key=lambda k:positions[k][0])
                if self.stage>=2:
                    from .shared import resolve
                    q,d=resolve(self,card,g,idx,positions,limits,candidates,banned,title)
                else:
                    q=self.one(g.q,'group',positions[last][1],limits[last][1])
                expression=self.text(q)
                if g.m not in expression or not GROUP_MARKER.search(g.m): raise GroundingError('scope_marker')
                if g.v not in expression or not self.dose_form(g.v): raise GroundingError('value_not_in_group')
                if self.stage<2: d=single(list(ranges(self.raw,g.v,*q)))
                if any(intersects(ab,q) for ab,k in banned) or PREP.search(self.raw,positions[last][1],q[0]):
                    raise GroundingError('group_in_note')
                if re.search('前三味',g.m) and len(idx)!=3: raise GroundingError('group_count')
                if self.modern:
                    if not re.fullmatch(r'(?:(?:以[上前]|已上|前三味)?[各俱均並并]|前三味|等[分份])',g.m):
                        raise GroundingError('scope_marker')
                    if any(not self.target[0]<=positions[k][0]<self.target[1] for k in idx):
                        if any(self.target[0]<=positions[k][0]<self.target[1] for k in idx):
                            if self.stage<4: raise GroundingError('partial_group_across_targets')
                            self.event('group','pending_cross_window',g.model_dump(),q,status='context',owner=title)
                    if [positions[k] for k in idx]!=sorted(positions[k] for k in idx):
                        raise GroundingError('group_order')
                    if any(k not in idx and positions[idx[0]][0]<v[0]<q[1] for k,v in positions.items()):
                        raise GroundingError('skipped_group_member')
                    if is_administration_dose_context(self.raw,*d):
                        raise GroundingError('administration_dose')
                    for j,k in enumerate(idx):
                        end=positions[idx[j+1]][0] if j+1<len(idx) else q[0]
                        extra=self.raw[positions[k][1]:end]
                        if candidates[k]['p']:
                            start,stop_p=candidates[k]['p']
                            if start>=positions[k][1] and stop_p<=end:
                                extra=self.raw[positions[k][1]:start]+self.raw[stop_p:end]
                            if intersects(candidates[k]['p'],q):raise GroundingError('processing_dose_overlap')
                        if DOSE.search(extra) or PREP.search(extra) or GROUP_MARKER.search(extra):
                            raise GroundingError('intervening_amount_or_scope')
                        if self.stage>=4 and extra:
                            raise GroundingError('unexplained_member_gap')
                if self.stage>=4:
                    # At this point the complete member run, all intervening gaps and the
                    # collective expression have independent proofs. An unlocatable p by
                    # itself invalidates processing, not the separately located quantity.
                    from .fields import _topic
                    for k in idx:
                        for issue in candidates[k]['issues']:
                            if issue.startswith('p:') and not candidates[k]['p']: continue
                            if issue=='model_uncertain' and _topic(card.rows[k].why)=='processing': continue
                            raise GroundingError('member_unverified')
                elif any(candidates[k]['issues'] for k in idx):
                    raise GroundingError('member_unverified')
                if self.stage>=4 and any(self.target[0]<=positions[k][0]<self.target[1] for k in idx):
                    self.group_claims.append(dict(title=title,scope=q,dose=d,
                        members=tuple(positions[k] for k in idx),condition=candidates[last]['c'],
                        window=self._window_id,target=self.target))
                for k in idx:
                    candidates[k].update(g=q,d=d)
                self.event('group','valid_group',g.model_dump(),q,status='confirmed',owner=title)
            except GroundingError as exc:
                problem=exc.reason
                self.event('group',problem,g.model_dump(),field='g',owner=title)
                for k in idx: candidates[k]['issues'].append(problem)
        for i,h in enumerate(card.rows):
            info=candidates[i]
            pos,p,d,c,g=(info[k] for k in ('h','p','d','c','g'))
            if pos is None: continue
            if h.d.startswith('@') and h.d[1:] not in groups:
                info['issues'].append('invalid_group_id')
            if self.target[0]>pos[0] or pos[0]>=self.target[1]:
                info['stage']='context'
                self.event('context','outside_target',h.model_dump(),pos,status='context',owner=title)
                continue
            if self.stage>=4:
                from .fields import decide
                decide(self,card,i,candidates,limits,stop,banned)
                continue
            if info['issues']:
                for reason in dict.fromkeys(info['issues']):
                    self.event('ingredient',reason,h.model_dump(),pos,owner=title)
                info['stage']='rejected' if any(x in REJECT for x in info['issues']) else 'review'
                continue
            oid='occ-'+source_hash_of(eid,str(pos))
            rec=SharedHerbRecord(oid,eid,record.formula_name,self.text(pos),normalize_text(self.text(pos)),
                    span(self.l,pos),processing=self.text(p),processing_evidence=span(self.l,p),
                    condition=self.text(c),raw_condition=self.text(c),condition_evidence=span(self.l,c),
                    raw_dose=self.text(d),resolved_dose=self.text(d),dose_mode='shared' if g else 'explicit' if d else 'missing',
                    dose_status='已识别' if d else '原文未载',dose_evidence=span(self.l,d),
                    absence_basis='原段无逐味量且模型明示未载' if not d else '',
                    absence_evidence={'herb':expand(span(self.l,pos))} if not d else None,
                    shared_group_id='shared-'+source_hash_of(eid,str(g)) if g else '',
                    shared_dose_expr=self.text(g),shared_dose_evidence=span(self.l,g),
                    role='addition' if c else 'base',herb_candidate_source='model')
            if self.modern:
                from extract.herb_match import WORDS,key
                term=WORDS.get(key(rec.herb_name))
                if term and term.get('canonical_candidate'):
                    rec.canonical_herb_candidate=term['canonical_candidate']
                    rec.herb_candidate_status='词形候选'
                    rec.herb_candidate_source=term['source']
                else:
                    rec.herb_candidate_status='保留原文'
            self.herbs.append(rec)
            self.meta[oid]=dict(origin='model',operation=h.op or ('加' if c else ''))
            if self.stage:
                self.meta[oid].update(source=self.origin,request_id=self.request_id)
            info.update(stage='validated',occurrence_id=oid)
            self.event('ingredient','valid',h.model_dump(),pos,status='confirmed',owner=title)

    def ingest(self,doc,window=None):
        self._window_id+=1
        a,l,r,b=window or (0,0,len(self.l.blocks),len(self.l.blocks))
        self.visible=self.l.bounds((a,b))
        self.target=self.l.bounds((l,r))
        if self.stage:
            from .screen import screen
            checked=screen(doc,self.l,(a,l,r,b),self.level)
            for issue in checked.defects:
                self.event('invalid_element',issue['reason'],issue,status='rejected')
            self.window_usable=checked.usable
            self.barriers.update(checked.barriers)
            if not checked.usable: return
            self.windows.append(self.target)
            self.holds=checked.holds
            doc=checked.document
        try:
            cards=Cards.model_validate(doc)
        except ValueError:
            # Quarantine invalid list members, never reinterpret their content as facts.
            clean=deepcopy(doc)
            if isinstance(clean,dict) and isinstance(clean.get('formulas'),list):
                if self.version=='v3' and isinstance(clean.get('notes'),list):
                    notes=[]
                    for note in clean['notes']:
                        try:
                            Attribute.model_validate(note)
                            notes.append(note)
                        except ValueError:
                            self.event('invalid_element','schema',note,field='notes')
                            # Unknown annotations may only supply a verified exclusion zone, never a new fact.
                            if (isinstance(note,dict) and isinstance(note.get('k'),str) and note['k'] in NOTE_KINDS
                                and isinstance(note.get('q'),str) and note['q']):
                                notes.append(dict(k=note['k'],q=note['q']))
                    clean['notes']=notes
                for f in clean['formulas']:
                    if not isinstance(f,dict): continue
                    for field,typ in (('g',Shared),('rows',Ingredient),('a',Attribute)):
                        if not isinstance(f.get(field),list): continue
                        valid=[]
                        for element in f[field]:
                            try: typ.model_validate(element)
                            except ValueError:
                                self.event('invalid_element','schema',element,field=field)
                            else: valid.append(element)
                        f[field]=valid
            try: cards=Cards.model_validate(clean)
            except ValueError:
                self.event('document','schema',fingerprint(doc))
                return
        if self.version!='v1':
            from .reconcile import reconcile
            reconcile(self,cards)
        if self.modern:
            from .repair import repair
            repair(self,cards)
        self.notes_text=cards.unresolved
        for u in cards.unresolved: self.event('unresolved','model_uncertain',u)
        notes,_=self.notes(cards.notes,None,*self.visible)
        counts=Counter(c.id for c in cards.formulas)
        anchors={}
        active=[]
        for card in cards.formulas:
            try:
                if counts[card.id]!=1: raise GroundingError('duplicate_id')
                t=self.title(card)
                if any(intersects(t,ab) for ab,k in notes): raise GroundingError('reference_title')
                if card.kind=='continuation':
                    prior=anchors.get(card.pre)
                    if card.pre==card.t and t in self.titles: prior=t
                    if self.stage>=4 and prior is None and self.anchors.get(card.pre)=={t} and t in self.owned_titles:
                        prior=t
                    if not prior or t!=prior: raise GroundingError('invalid_continuation')
                elif t in anchors.values(): raise GroundingError('duplicate_entry')
                key='entry-'+source_hash_of(self.l.ident,str(t))
                if t not in self.titles:
                    self.titles[t]=FormulaInstanceRecord(key,normalize_text(self.text(t)),self.text(t),False,span(self.l,t))
                anchors[card.id]=t
                if self.stage>=4 and self.target[0]<=t[0]<self.target[1]:
                    self.owned_titles.add(t)
                    self.anchors[card.id].add(t)
                active.append((t,card))
                self.event('title','valid',card.t,t,status='confirmed')
            except GroundingError as exc:
                self.event('formula',exc.reason,card.model_dump(),field='t')
                for i,h in enumerate(card.rows):
                    self.located.append(dict(window=self._window_id,owner=None,index=i,raw=h.model_dump(),h=None,p=None,d=None,
                                             c=None,g=None,stage='owner_failed',issues=[exc.reason]))
        for t,card in sorted(active,key=lambda x:x[0]):
            stop=min([x[0] for x in (*self.titles,*self.barriers) if x[0]>t[0]]+[self.visible[1]])
            for u in card.unresolved: self.event('unresolved','model_uncertain',u,owner=t)
            barred,attributes=self.notes(card.a,t,t[1],stop)
            banned=self.boundaries(t,stop,barred+notes)
            record=self.titles[t]
            for kind,ab,context in attributes:
                if self.stage>=4 and (self.l.requires_review(ab) or self.l.requires_review(t)):
                    self.event('attribute','ocr_review',self.text(ab),ab,owner=t,status='review')
                    continue
                if any(intersects(ab,region) for region,typ in banned if typ not in ('制法','服法')):
                    self.event('attribute','comment_attribute',self.text(ab),ab,owner=t)
                    continue
                if not self.target[0]<=ab[0]<self.target[1]:
                    self.event('attribute','outside_target',self.text(ab),ab,status='context',owner=t)
                    continue
                attr=FormulaAttributeRecord(record.entry_id,kind,self.text(ab),self.text(context),span(self.l,ab))
                if attr not in record.attributes: record.attributes.append(attr)
                self.event('attribute','valid',self.text(ab),ab,status='confirmed',owner=t)
            self.rows(card,t,stop,banned+[(ab,k) for k,ab,ctx in attributes])

    def finish(self):
        if self.stage>=4:
            from .fields import close_groups
            close_groups(self)
        by_pos=defaultdict(list)
        for h in self.herbs:
            by_pos[self.l.point(expand(h.herb_evidence)[0])[0]].append(h)
        clean=[]
        for pos,items in sorted(by_pos.items()):
            if len({fingerprint(h.to_dict()) for h in items})>1:
                self.event('window','window_conflict',[h.occurrence_id for h in items])
            else:
                clean.append(items[0])
                if len(items)>1: self.event('window','deduplicated',items[0].occurrence_id,status='context')
        out=project(self.l,[self.titles[t] for t in sorted(self.titles)],clean,self.audit,self.aux,self.meta,
                    field_mode=self.stage>=4)
        out.update(located=self.located,proofs=self.proofs,version=self.version,amendments=self.amendments)
        return out


def compile_cards(layout,doc,level=2,version='v1'):
    c=Compiler(layout,level=level,version=version)
    c.ingest(doc)
    return c.finish()
