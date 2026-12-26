"""Dependent field decisions kept alongside existing SharedHerbRecord instances."""
from __future__ import annotations

from collections import defaultdict
import re

from app.schemas import source_hash_of
from extract.formula_card_extraction import SharedHerbRecord
from extract.herb_match import WORDS, key
from ocr.normalize import normalize_text
from .compiler import COMMENT, DOSE, PREP, GROUP_MARKER, intersects
from .layout import CITE, literal
from .projection import span, expand
from .shared import LONGER, STOP

CONFIRMED='confirmed'
REVIEW='review'
ABSENT='not_recorded'
UNKNOWN='unknown'
REJECTED='rejected'
DEPENDENTS={
    'herb':('position','type','owner','composition','role','operation','condition','processing',
            'processing_owner','dose','dose_owner','shared','members'),
    'owner':('composition','dose_owner','processing_owner','shared','members'),
    'composition':('dose_owner','processing_owner','shared','members'),
    'role':('composition','operation','condition','dose_owner','processing_owner','shared','members'),
    'operation':('role','composition','condition','dose_owner','processing_owner','shared','members'),
    'condition':('role','composition','operation','dose_owner','processing_owner','shared','members'),
    'dose':('dose_owner','shared','members'),
    'shared':('dose','dose_owner','members'),
    'members':('dose','dose_owner','shared'),
    'processing':('processing_owner',)
}
KEYS={'d':'dose','p':'processing','h':'herb','c':'condition','op':'operation','g':'shared',
      'why':'composition','剂量':'dose','劑量':'dose','炮制':'processing','药名':'herb','藥名':'herb',
      '条件':'condition','加减':'operation','方剂':'owner','group':'shared','scope':'members',
      'formula':'owner','ingredient':'herb','dose_owner':'dose','processing_owner':'processing'}
END=re.compile(r'每服|每次|每用|右[為爲为件藥药剉銼研搗]|上[件藥药為爲为剉銼]|共[為爲为]|'
               r'水[一二三四五六七八九十半]+[鍾盞盅碗钟盏杯]煎|水煎|煎服|用水煎|為細末|煎至|服之|作引')
DOUBT=re.compile(r'疑|不[明详詳定清知確确足]|未[明詳详能定確确]|難|难|或[為为係系屬属有]|可能|待[核考定]|無法|无法|归属|歸屬|[?？]')
UNCLEAR=re.compile(r'疑|不|未|難|难|或|可能|待|無|无|模糊|歧|含混|矛盾|衝突|冲突|殘|残|缺|辨|[?？]')
NEGATIVE=re.compile(r'(?:原文)?未[載载註注書书記记明][錄录]?[。；，、, ]*$|未載[劑剂]量$|未载[劑剂]量$')
QTY=re.compile(r'劑量|剂量|分量|用量|等[份分]|份量|數量|数量|量[有存不疑]|各[一二三四五六七八九十半]')
CONDITION={'conditional_as_base','missing_condition','non_addition_operation','unverified_addition','condition_scope'}
PASSAGE={'preparation_as_base','administration_as_base'}
NOBASE=re.compile(r'(?:[若如或](?!上[製制法])[^去加減增換各錢钱分兩两]{1,12}|[另又一]方)(?:加|去|減|增|換)[^若如或每各錢钱分兩两]{0,16}$')
FREEREF=re.compile(r'B[1-9]\d*(?:\.S[1-9]\d*)?(?:#\d+)?[:：]')


def mark(meta,field,reason):
    """Only the affected assertion and its dependents are demoted."""
    field=KEYS.get(field,field)
    states=meta['field_states']
    if field not in states: field='composition'
    refs=meta['field_reasons'].setdefault(field,[])
    if reason not in refs: refs.append(reason)
    for name in (field,*DEPENDENTS.get(field,())):
        if name in ('shared','members') and not meta.get('group_reference') and field not in ('shared','members'):
            continue
        if states[name]!=REJECTED: states[name]=REVIEW
    meta['review_fields']=[k for k,v in states.items() if v==REVIEW and k!='canonical']


def _topic(note):
    if QTY.search(note): return 'dose'
    if re.search('炮[製制]|修治|製法|制法',note): return 'processing'
    if re.search('各[錢钱兩两分]|各.{0,4}半[归歸]',note): return 'dose'
    if re.search('條件|条件|加減|加减|去藥|去药',note): return 'condition'
    if re.search('方[名劑剂]|所屬|所属|歸方|归方',note): return 'owner'
    if re.search('疑[為为]|字形|疑字|異體|异体|正名|规范名|規範名',note): return 'canonical'
    if re.search('藥名|药名|藥材|药材',note): return 'herb'
    return 'composition'


def _binds(c,note,info,card,local):
    """Free text must point to this occurrence, by a checked source citation or an unambiguous name."""
    h=info['h']
    if not h: return False
    word=c.text(h)
    if word not in note: return False
    refs=list(FREEREF.finditer(note))
    if refs:
        for j,m in enumerate(refs):
            end=refs[j+1].start() if j+1<len(refs) else len(note)
            text=note[m.end():end]
            prefix=m.group()
            for k in range(len(word),min(256,len(text))+1):
                if not text[:k].endswith(word): continue
                try:
                    hits=c.l.matches(prefix+text[:k],c.level,c.visible)
                except ValueError: continue
                if len(hits)==1 and hits[0][1]==h[1]: return True
        return False
    if local:
        return sum(literal(x.h)==word for x in card.rows)==1
    return c.raw.count(word)==1


def _evidence(c,info):
    return {k:expand(span(c.l,info[k])) for k in ('h','c','p','d','g') if info.get(k)}


def _annotated_group(c,info):
    """A bare scope question may be resolved by one complete printed small-type annotation.

    A direct negative, an uncertain ingredient/group, missing tracks, a gap, two possible
    readings or an open edge never qualifies. Global closure is still mandatory.
    """
    scope=info.get('g')
    if not scope or c.level!=2 or info['issues']: return False
    claims=[g for g in c.group_claims if g['scope']==scope and g['window']==c._window_id]
    if len(claims)!=1: return False
    claim=claims[0]
    members=claim['members']
    if (claim['condition'] or len(members)<2 or members[-1][1]!=scope[0]
            or not all(x[1]==y[0] for x,y in zip(members,members[1:]))): return False
    pieces=[s for s in c.l.slices if s[0]<scope[1] and s[1]>scope[0]]
    if (not pieces or pieces[0][0]!=scope[0] or pieces[-1][1]!=scope[1]
            or [s[4] for s in pieces] not in (['single_track'],['dual_right','dual_left'])): return False
    ids={(s[2],next(v[4] for v in c.l.blocks[s[2]]['segments'] if v[0]==s[3])) for s in pieces}
    if len(pieces)>1 and (len(ids)!=1 or next(iter(ids))[1] is None): return False
    runs=[s for s in c.l.slices if s[0]<scope[0] and s[1]>members[0][0]]
    return bool(runs and runs[0][0]==members[0][0] and runs[-1][1]==scope[0] and
                all(s[4]=='large' for s in runs) and c.text(scope).startswith(('各','俱','以上各','已上各')))


def _direct_amount(c,info,limit,banned):
    """Recover a printed adjacent independent quantity only in a fully bounded gap."""
    cursor=info['h'][1]
    if info['p']:
        if info['p'][0]!=cursor: return None
        cursor=info['p'][1]
    if cursor>=limit or (limit==c.visible[1] and (limit<len(c.raw) or getattr(c.l,'open_end',False))):
        return None
    for pattern in (PREP,END,COMMENT):
        m=pattern.search(c.raw,cursor,limit)
        if m: limit=m.start()
    for (a,z),kind in banned:
        if a<=cursor<z: return None
        if cursor<a<limit: limit=a
    text=c.raw[cursor:limit]
    if (not text or GROUP_MARKER.search(text) or not c.dose_form(text)
            or not DOSE.match(text) or len(text)>16): return None
    from extract.llm_validate import is_administration_dose_context
    if is_administration_dose_context(c.raw,cursor,limit): return None
    if c.level!=2 or c.l.matches(c.l.cite((cursor,limit)),2,c.visible)!=[(cursor,limit)]: return None
    return cursor,limit


def _absence(c,card,i,candidates,stop,banned):
    """Bound the *whole* ingredient scope, not just the next printed character."""
    info=candidates[i]
    start=info['h'][1]
    end=stop
    for (a,z),typ in banned:
        if a>=start and typ in ('制法','服法','方歌','评注','引用','主治','功效'): end=min(a,end)
    for pattern in (PREP,END,COMMENT):
        m=pattern.search(c.raw,start,end)
        if m: end=m.start()
    # A verified condition opens a new ingredient segment.
    for j,other in candidates.items():
        q=other['c']
        if q and start<=q[0]<end and q!=info['c']: end=q[0]
    next_links=sorted(((v['h'][0],v) for j,v in candidates.items() if j!=i and v['h'] and start<=v['h'][0]<end),
                      key=lambda pair:pair[0])
    cursor=start
    local_end=next_links[0][0] if next_links else end
    if info.get('p') and 'processing_scope' not in info['issues'] and info['p'][0]==cursor and info['p'][1]<=local_end:
        cursor=info['p'][1]
    tail=c.raw[cursor:local_end]
    if DOSE.search(tail) or GROUP_MARKER.search(tail) or re.search(r'少[許许]|些[許许]|[錢钱兩两斤分]半',tail):
        return 'unexplained_dose',end
    for j,(_,v) in enumerate(next_links):
        if info['c']!=v['c']: break
        # An independent dose is an actual boundary. A group or unbound collective
        # tail can govern the preceding unmeasured sequence, even across leaves.
        if v['raw']['d'].startswith('@') or v.get('g'): return 'possible_shared_tail',end
        x=v['h'][1]
        y=next_links[j+1][0] if j+1<len(next_links) else end
        if GROUP_MARKER.search(c.raw,x,y): return 'possible_shared_tail',end
        if v['d'] or DOSE.search(c.raw,x,y): break
    if end==stop==c.visible[1] and end<len(c.raw):
        return 'unclosed_context',end
    if end==len(c.raw) and getattr(c.l,'open_end',False): return 'open_excerpt',end
    return '',end


def start_meta(c,h,info,card):
    share=h.d.startswith('@')
    fields=dict(herb=CONFIRMED,position=CONFIRMED,type=CONFIRMED,canonical=UNKNOWN,
                owner=CONFIRMED,composition=CONFIRMED,role=CONFIRMED,
                operation=CONFIRMED if h.op or h.c else ABSENT,condition=CONFIRMED if h.c else ABSENT,
                processing=CONFIRMED if h.p else ABSENT,processing_owner=CONFIRMED if h.p else UNKNOWN,
                dose=ABSENT if h.d=='-' else CONFIRMED,dose_owner=UNKNOWN if h.d=='-' else CONFIRMED,
                shared=CONFIRMED if share else UNKNOWN,members=CONFIRMED if share else UNKNOWN)
    return dict(field_states=fields,field_reasons={},review_fields=[],origin='model',source=c.origin,
                request_id=c.request_id,operation=h.op or ('加' if h.c else ''),
                formula_ref=card.id,ingredient_ref=h.i,group_reference=h.d[1:] if share else '',
                candidate=info['raw'],candidate_evidence=_evidence(c,info),window=c._window_id)


def apply_states(rec,meta):
    """Null uncertain record fields. Original quotations remain in candidate_evidence."""
    state=meta['field_states']
    if state['composition']!=CONFIRMED:
        rec.role='review'
        rec.condition=rec.raw_condition=''
        rec.condition_evidence=None
    if state['dose']==REVIEW or state['dose_owner']==REVIEW:
        rec.dose_status='待核'
        rec.dose_mode='review'
        rec.resolved_dose=rec.raw_dose=''
        rec.dose_evidence=None
        rec.shared_group_id=rec.shared_dose_expr=''
        rec.shared_dose_evidence=None
        rec.absence_evidence=None
        rec.absence_basis=''
        rec.dose_conflict_reason='|'.join(dict.fromkeys(x for v in meta['field_reasons'].values() for x in v))
    if state['processing']==REVIEW or state['processing_owner']==REVIEW:
        rec.processing=''
        rec.processing_evidence=None
    if state['herb']!=CONFIRMED: rec.canonical_herb_candidate=''


def decide(c,card,i,candidates,limits,stop,banned):
    h=card.rows[i]
    info=candidates[i]
    title=info['owner']
    formula=c.titles[title]
    pos,p,d,cond,g=(info[k] for k in ('h','p','d','c','g'))
    meta=start_meta(c,h,info,card)
    # Explicit non-ingredient passages and serving ingredients are excluded from the table.
    if c.raw.startswith(('作引','為引','为引'),pos[1]):
        info['issues'].append('passage_药引')
    if any(s.startswith('passage_') or s in PASSAGE for s in info['issues']):
        info.update(stage='rejected',field_states=dict(herb=REJECTED,composition=REJECTED))
        for s in info['issues']: c.event('ingredient',s,h.model_dump(),pos,owner=title,status='rejected')
        return
    if info['issues'] and 'overlap_or_owner' in info['issues'] and 'wrong_owner' not in info['issues']:
        mark(meta,'herb','overlapping_occurrences')
    for reason in dict.fromkeys(info['issues']):
        if reason=='model_uncertain': mark(meta,_topic(h.why),reason)
        elif reason in ('wrong_owner','overlap_or_owner'): mark(meta,'owner',reason)
        elif reason in CONDITION: mark(meta,'condition',reason)
        elif reason in ('processing_scope','processing_dose_overlap'):
            mark(meta,'processing',reason)
            if reason=='processing_dose_overlap': mark(meta,'dose',reason)
        elif reason=='unexplained_dose' and h.d=='-' and c.stage>=6: pass
        elif reason.startswith(('p:','d:','c:')):
            mark(meta,reason[0],reason[2:])
        else: mark(meta,'dose',reason)
    for u in c.holds:
        if u['formula_id']!=card.id: continue
        if u['ingredient_id'] and u['ingredient_id']!=h.i: continue
        if u['group_id'] and '@'+u['group_id']!=h.d: continue
        mark(meta,u['field'],u['reason'])
    if h.p and not p: mark(meta,'processing','unlocated_processing')
    if h.c and not cond: mark(meta,'condition','unlocated_condition')
    if h.d!='-' and not d: mark(meta,'dose','unverified_dose')
    if c.stage>=6:
        for notes,local in ((card.unresolved,True),(c.notes_text,False)):
            for note in notes:
                if (DOUBT.search(note) or (h.d=='-' and QTY.search(note) and not NEGATIVE.search(note))) and _binds(c,note,info,card,local):
                    field=_topic(note)
                    if (c.stage>=7 and field=='dose' and not UNCLEAR.search(note)
                            and not meta['review_fields'] and _annotated_group(c,info)):
                        c.event('uncertainty','verified_printed_scope',dict(note=note,scope=g,dose=d),
                                pos,field=field,owner=title,status='context')
                        meta.setdefault('resolved_checks',[]).append(dict(field=field,note=note,
                             reason='closed_large_run_single_annotation',scope=g,dose=d))
                        continue
                    mark(meta,field,'linked_uncertainty')
                    meta.setdefault('uncertainty',[]).append(dict(formula_id=card.id,ingredient_id=h.i,
                         group_id=meta['group_reference'],field=field,reason=note,evidence=h.h))
        if h.d=='-':
            if h.why: mark(meta,'dose','negative_with_doubt')
            reason,end=_absence(c,card,i,candidates,stop,banned)
            meta['absence_scope']=(pos[1],end)
            if (reason=='unexplained_dose' and c.stage>=7 and not meta['review_fields']
                  and not any(iid==h.i for gr in card.g for iid in gr.ids)):
                recovered=_direct_amount(c,info,limits[i][1],banned)
                if recovered:
                    d=info['d']=recovered
                    reason=''
                    meta['field_states'].update(dose=CONFIRMED,dose_owner=CONFIRMED)
                    meta['candidate_evidence']=_evidence(c,info)
                    c.amendments.append(dict(change='adjacent_verbatim_amount',window=c._window_id,
                        formula=card.id,ingredient=h.i,raw_quote='-',resolved_quote=c.l.cite(d),
                        resolved_span=d,amendment_reason='whole_closed_gap_is_independent_amount'))
            if reason: mark(meta,'dose',reason)
    if d and not g:
        suffix=c.raw[d[1]:limits[i][1]]
        if LONGER.match(suffix): mark(meta,'dose','incomplete_amount')
        gap=c.raw[pos[1]:d[0]]
        if p and pos[1]<=p[0]<p[1]<=d[0] and 'processing_scope' not in info['issues']:
            gap=c.raw[pos[1]:p[0]]+c.raw[p[1]:d[0]]
        if DOSE.search(gap) or re.match(r'^(?:或|又|一作|一云|另|亦作|一曰)(?:用)?(?:'+DOSE.pattern+r')',suffix):
            mark(meta,'dose','competing_quantity')
        if d[0]>pos[1] and GROUP_MARKER.search(c.raw,pos[1],d[0]):
            mark(meta,'dose','unassigned_collective')
        if END.search(c.raw,pos[1],d[0]) or STOP.search(c.raw,pos[1],d[0]):
            mark(meta,'dose','preparation_dose')
    if cond and h.op in ('','加'):
        gap=c.raw[cond[1]:pos[0]]
        if '加' not in gap or re.search('去|換|換入|減|减|换',gap):
            mark(meta,'condition','ambiguous_direction')
    if not cond and NOBASE.search(c.raw[max(title[1],pos[0]-26):pos[0]]):
        mark(meta,'condition','possible_modification')
    oid='occ-'+source_hash_of(formula.entry_id,str(pos))
    rec=SharedHerbRecord(oid,formula.entry_id,formula.formula_name,c.text(pos),normalize_text(c.text(pos)),
              span(c.l,pos),processing=c.text(p),processing_evidence=span(c.l,p),condition=c.text(cond),
              raw_condition=c.text(cond),condition_evidence=span(c.l,cond),raw_dose=c.text(d),resolved_dose=c.text(d),
              dose_mode='shared' if g else 'explicit' if d else 'missing',dose_status='已识别' if d else '原文未载',
              dose_evidence=span(c.l,d),absence_basis='逐味未载并核查配伍边界' if h.d=='-' and not d else '',
              absence_evidence={'herb':expand(span(c.l,pos)),'scope':meta.get('absence_scope')} if h.d=='-' and not d else None,
              shared_group_id='shared-'+source_hash_of(formula.entry_id,str(g)) if g else '',
              shared_dose_expr=c.text(g),shared_dose_evidence=span(c.l,g),
              role='addition' if cond else 'base',herb_candidate_source='model')
    term=WORDS.get(key(rec.herb_name))
    if term and term.get('canonical_candidate'):
        rec.canonical_herb_candidate=term['canonical_candidate']
        rec.herb_candidate_source=term['source']
        rec.herb_candidate_status='词形候选'
        meta['field_states']['canonical']=REVIEW
    else:
        rec.herb_candidate_status='保留原文'
    apply_states(rec,meta)
    info.update(stage='partial' if meta['review_fields'] else 'validated',occurrence_id=oid,
                field_states=meta['field_states'])
    if oid in c.meta:
        # Keep the shared evidence and restrict a replay conflict to differing fields.
        old=next(x for x in c.herbs if x.occurrence_id==oid)
        prior=c.meta[oid]
        prior.setdefault('additional_claims',[]).append(meta)
        mismatched=[]
        for field,attributes in [('condition',('role','condition_evidence')),('processing',('processing_evidence',)),
                                 ('dose',('dose_status','dose_evidence','shared_dose_evidence'))]:
            if any(getattr(old,k)!=getattr(rec,k) for k in attributes):
                mark(prior,field,'conflicting_repeated_claim')
                mismatched.append(field)
        for name,issues in meta['field_reasons'].items():
            for issue in issues: mark(prior,name,issue)
        apply_states(old,prior)
        c.event('window','conflicting_repeated_claim' if mismatched else 'deduplicated',
                dict(occurrence=oid,different=mismatched),pos,owner=title,status='review' if mismatched else 'context')
    else:
        c.herbs.append(rec)
        c.meta[oid]=meta
    for field,reasons in meta['field_reasons'].items():
        for why in reasons:
            c.event('ingredient',why,h.model_dump(),pos,field=field,owner=title,status='review')
    if meta['field_states']['herb']==CONFIRMED:
        c.event('ingredient','verified_entity',h.model_dump(),pos,status='confirmed',owner=title)



def close_groups(c):
    """Commit only if independently owned members cover an identical complete group."""
    from .fusion import extent
    owners={f.entry_id:t for t,f in c.titles.items()}
    # Competing owners for the same physical mention must leave a review row and
    # the isolated surface entity. An actual boundary conflict also holds the entity.
    occurrences=defaultdict(list)
    for h in c.herbs:
        occurrences[extent(c.l,expand(h.herb_evidence))[0]].append(h)
    kept=[]
    for _,rivals in sorted(occurrences.items()):
        h=rivals[0]
        kept.append(h)
        if len(rivals)==1: continue
        extents={extent(c.l,expand(v.herb_evidence)) for v in rivals}
        meta=c.meta[h.occurrence_id]
        field='herb' if len(extents)>1 else 'owner'
        meta['competing_claims']=[dict(record=v.to_dict(),metadata=c.meta[v.occurrence_id]) for v in rivals[1:]]
        mark(meta,field,'competing_occurrence')
        apply_states(h,meta)
        c.event('window','competing_occurrence',sorted(extents),field=field,status='review')
    c.herbs=kept
    by_pos=defaultdict(list)
    links=defaultdict(list)
    for h in c.herbs:
        at=extent(c.l,expand(h.herb_evidence))
        by_pos[at].append(h)
        meta=c.meta[h.occurrence_id]
        owner=owners[h.entry_id]
        if c.l.ocr:
            # OCR review status is provenance. A later quotation cannot upgrade it.
            for field,ev in [('owner',c.titles[owner].evidence),('herb',h.herb_evidence),
                    ('dose',h.dose_evidence),('processing',h.processing_evidence),
                    ('condition',h.condition_evidence),('shared',h.shared_dose_evidence)]:
                if ev and c.l.requires_review(extent(c.l,expand(ev))):
                    mark(meta,field,'ocr_review')
                    c.event('ocr','ocr_review',dict(occurrence=h.occurrence_id),at,owner=owner,
                            field=field,status='review')
            scope=meta.get('absence_scope')
            if h.dose_status=='原文未载' and scope and c.l.requires_review(scope):
                mark(meta,'dose','ocr_review_in_scope')
            apply_states(h,meta)
        if meta['source']=='rules_fallback': continue
        if (owner not in c.owned_titles or any(owner[1]<=t[0]<at[1] for t in c.titles if t in c.owned_titles)):
            mark(meta,'owner','no_unique_target_anchor')
            apply_states(h,meta)
        if h.shared_dose_evidence: links[extent(c.l,expand(h.shared_dose_evidence))].append(h)
    proposals=defaultdict(list)
    for g in c.group_claims:
        proposals[g['scope']].append(g)
    failed=set()
    for scope,claims in proposals.items():
        memberships={(g['members'],g['title'],g['dose'],g['condition']) for g in claims}
        g=claims[0]
        actual={extent(c.l,expand(h.herb_evidence)) for h in links.get(scope,[])}
        exact=(len(memberships)==1 and set(g['members'])==actual
               and all(any(left<=x<right for left,right in c.windows) for x in (scope[0],scope[1]-1)))
        for at in g['members']:
            group=by_pos.get(at,[])
            specific=[h for h in group if h.shared_dose_evidence and
                      extent(c.l,expand(h.shared_dose_evidence))==scope]
            if not specific or len(specific)!=len(group) or any(
                    (owners[h.entry_id]!=g['title'] or h.dose_status!='已识别'
                     or c.meta[h.occurrence_id]['field_states']['composition']!='confirmed')
                    for h in group):
                exact=False
        if not exact: failed.add(scope)
        if len(claims)>1 and exact:
            c.event('group','confirmed_across_windows',claims,scope,owner=g['title'],status='confirmed')
    # Conflicting membership at another scope invalidates both affected quantities.
    memberships=defaultdict(set)
    for g in c.group_claims:
        for at in g['members']: memberships[at].add(g['scope'])
    for scopes in memberships.values():
        if len(scopes)>1: failed.update(scopes)
    for scope in sorted(failed):
        c.event('group','incomplete_or_disputed_scope',proposals[scope],scope)
        for h in links.get(scope,[]):
            meta=c.meta[h.occurrence_id]
            mark(meta,'members','incomplete_or_disputed_scope')
            apply_states(h,meta)
    # Context-only titles must never become independent formula output.
    used={h.entry_id for h in c.herbs}
    for t,f in list(c.titles.items()):
        if t not in c.owned_titles and f.entry_id not in used:
            del c.titles[t]

