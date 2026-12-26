"""Resolve evidence-indexed conflicts before projecting a single set of records."""
from __future__ import annotations
from collections import defaultdict
from copy import deepcopy
import re

from .compiler import Compiler, intersects
from .projection import expand
from .layout import literal

POLICIES={'agreement','guard','fill','local'}
SCOPE=re.compile(r'^(以上各|已上各|前三味各|各|俱|均|等分|等份)')

def extent(layout,parts):
    """Return the unique contiguous source interval of a structured field."""
    seq=[layout.point(e) for e in parts]
    if not seq or any(x[1]!=y[0] for x,y in zip(seq,seq[1:])):
        raise ValueError('missing or discontinuous source')
    return seq[0][0],seq[-1][1]

def joint_heading(c,source,model):
    """Allow a rule prefix to be removed only with a corroborating ordinal on an adjacent entry."""
    from .reconcile import ORDINALS,unique
    at=unique(c,source)
    if not at or not model:return source
    a,z=at
    # Context-only hypotheses can repeat the same heading with a different prefix.
    # Only actual target anchors can corroborate the ordinal sequence.
    nearby=sorted(model.owned_titles if model.stage>=4 else model.titles)
    for i,(x,y) in enumerate(nearby):
        if y!=z or x<=a:continue
        part=c.raw[a:x]
        prefix=ORDINALS.get(part)
        if not prefix or not any(b['offset']==a for b in c.l.blocks):continue
        for other in (i-1,i+1):
            if not 0<=other<len(nearby):continue
            left=nearby[other][0]
            offset=max(b['offset'] for b in c.l.blocks if b['offset']<=left)
            if ORDINALS.get(c.raw[offset:left])==prefix+(other-i):
                new=c.l.cite((x,y))
                c.amendments.append(dict(window=0,change='paired_number_sequence',before=source,after=new))
                return new
    return source


def rules_to_cards(layout,rules,version,model=None):
    """Convert only source-checked claims. Never convert 待核 to a missing printed dose."""
    if not rules or rules.get('id')!=layout.ident:
        raise ValueError('wrong rules')
    c=Compiler(layout,version=version)
    def cite(parts):
        try:return layout.cite(extent(layout,parts))
        except (TypeError,ValueError,KeyError,IndexError):return ''
    def q(field):
        return cite(((field or {}).get('source') or {}).get('sources',[]))
    cards=[]
    for n,f in enumerate(rules['formulas'],1):
        t=q(f.get('name_field'))
        if not t:
            c.event('rule_title','missing_rule_proof',f.get('entry_id'))
            continue
        if version=='v3':t=joint_heading(c,t,model)
        card=dict(id='R'+str(n),t=t,rows=[],a=[],g=[])
        cards.append(card)
        for attr in f.get('attributes',[]):
            source=cite(attr.get('evidence',[]))
            if source and attr.get('kind') in ('主治','功效','别名','禁忌'):
                card['a'].append(dict(k=attr['kind'],q=source))
            else:c.event('rule_attribute','unsupported_rule_attribute',attr)
        grouped=defaultdict(list)
        for j,r in enumerate(f['rows'],1):
            src=r.get('dose') or {}
            h=q(r.get('herb'))
            p=q(r.get('processing'))
            cond=q(r.get('condition'))
            known=src.get('status')=='已识别'
            d=q(src) if known else '-' if src.get('status')=='原文未载' else '?'
            if known and src.get('shared') and r.get('shared_source'):
                full=cite(r['shared_source'].get('sources',[]))
                if d and full and literal(d) in literal(full):
                    da,dz=extent(layout,src['source']['sources'])
                    a,z=extent(layout,r['shared_source']['sources'])
                    d=full if a<=da<dz<=z else ''
                else:d=''
            if (not h or not d or (r.get('processing') and not p) or
                    (r.get('role')=='addition' and not cond) or (r.get('condition') and not cond)):
                c.event('rule_row','missing_rule_proof',dict(t=t,h=h,d=d,p=p,c=cond))
                continue
            rr=dict(i='r'+str(j),h=h,d=d,p=p,c=cond,op='加' if cond else '')
            if src.get('shared') and known:grouped[d].append(rr)
            card['rows'].append(rr)
        for j,(dose,rows) in enumerate(grouped.items(),1):
            text=literal(dose)
            m=SCOPE.match(text)
            if not m or len(rows)<2:
                for r in rows:r['d']='?'
                c.event('rule_group','invalid_rule_scope',dict(dose=dose,ids=[r['i'] for r in rows]))
                continue
            value=text[m.end():] or text
            gid='rg'+str(j)
            card['g'].append(dict(i=gid,q=dose,m=m.group(),v=value,ids=[r['i'] for r in rows]))
            for r in rows:r['d']='@'+gid
    c.ingest({'formulas':cards})
    return c


def facts(c):
    byid={f.entry_id:ab for ab,f in c.titles.items()}
    groups=defaultdict(set)
    def at(obj):
        return extent(c.l,expand(obj)) if obj else None
    claims=[]
    for h in c.herbs:
        d=dict(owner=byid[h.entry_id],h=at(h.herb_evidence),p=at(h.processing_evidence),
               c=at(h.condition_evidence),role=h.role,d=at(h.dose_evidence),
               status=h.dose_status,scope=at(h.shared_dose_evidence))
        if d['scope']: groups[d['scope']].add(d['h'])
        claims.append((h,d))
    for h,d in claims:
        d['members']=sorted(groups.get(d['scope'],()))
    return claims


def disagreement(m,r):
    if m['owner']!=r['owner']:return 'owner_conflict'
    if m['h']!=r['h']:return 'boundary_conflict'
    if (m['role'],m['c'])!=(r['role'],r['c']):return 'condition_conflict'
    if (m['status'],m['d'])!=(r['status'],r['d']):return 'dose_conflict'
    if m['scope']!=r['scope']:return 'scope_conflict'
    if m['members']!=r['members']:return 'membership_conflict'
    if m['p']!=r['p'] and r['p']:return 'processing_conflict'
    return ''


def local_fallback(c,rules,failures):
    """Admit verified rule claims only at failed target positions, never a partial shared range."""
    old=rules_to_cards(c.l,rules,'v3',c)
    occupied=[m['h'] for _,m in facts(c)]
    for failure in failures:
        left,right=failure['span']
        kept=[]
        for h,r in facts(old):
            if not left<=r['h'][0]<right: continue
            title=r['owner']
            reason=''
            if any(intersects(r['h'],a) for a in occupied):
                reason='occupied'
            elif title not in c.titles and (not left<=title[0]<right or any(intersects(t,title) for t in c.titles)):
                reason='unverified_anchor'
            elif any(title[1]<=t[0]<r['h'][1] for t in c.titles): reason='cross_title'
            elif (r['scope'] and (not all(left<=a<z<=right for a,z in r['members']) or
                    not left<=r['scope'][0]<r['scope'][1]<=right)): reason='partial_group'
            elif (c.l.ocr and (c.l.requires_review(title) or c.l.requires_review(r['c']) or
                    c.l.requires_review(r['h']) or c.l.requires_review(r['d']) or
                    c.l.requires_review(r['scope']) or any(c.l.requires_review(x) for x in r['members']))):
                reason='ocr_review'
            elif not r['d']: reason='negative_evidence'
            elif not all(left<=span[0]<span[1]<=right for span in (r['h'],r['d'],r['p'],r['c']) if span):
                reason='outside_fallback'
            if reason:
                c.event('fallback',reason,r,r['h'],owner=title)
            else: kept.append((h,r))
        approved={f['h'] for _,f in kept}
        count=0
        for h,r in kept:
            if not set(r['members'])<=approved: continue
            t=r['owner']
            if t not in c.titles:
                f=deepcopy(old.titles[t])
                f.attributes=[]
                c.titles[t]=f
            c.herbs.append(h)
            c.meta[h.occurrence_id]=dict(old.meta[h.occurrence_id],origin='rules',source='rules_fallback',
                                         request_id=failure['request_id'])
            if c.stage>=4:
                c.meta[h.occurrence_id].update(rule_fields(h))
            occupied.append(r['h'])
            c.event('fallback','rules_fallback',r,r['h'],owner=t,status='confirmed')
            count+=1
        if count: failure.update(source='rules_fallback',verified_rows=count)
        c.event('window','model_unavailable_in_target',dict(failure),failure['span'])
    return c


def rule_fields(h):
    fields=dict(herb='confirmed',position='confirmed',type='confirmed',canonical='unknown',owner='confirmed',
                composition='confirmed',role='confirmed',operation='confirmed' if h.condition else 'not_recorded',
                condition='confirmed' if h.condition else 'not_recorded',processing='confirmed' if h.processing else 'not_recorded',
                processing_owner='confirmed' if h.processing else 'unknown',dose='confirmed',dose_owner='confirmed',
                shared='confirmed' if h.shared_group_id else 'unknown',members='confirmed' if h.shared_group_id else 'unknown')
    return dict(field_states=fields,field_reasons={},review_fields=[],group_reference=h.shared_group_id)


def combine(c,rules,policy):
    """In-place selection before finish(). A conflict blocks the entire affected group."""
    if policy not in POLICIES or c.level!=2:
        raise ValueError('unsupported policy or input level')
    old=rules_to_cards(c.l,rules,'v3' if c.stage else c.version,c)
    model=facts(c)
    rule=facts(old)
    for ev in old.audit:
        if ev['status']!='confirmed':
            c.event('rule_validation',ev['reason'],ev,status='context')
    for change in old.amendments:
        c.amendments.append(dict(change,source='rules'))
    if policy=='local':
        for t,v in old.titles.items():
            if t not in c.titles:
                if any(intersects(t,x) for x in c.titles):
                    c.event('rule_title','title_overlap',dict(title=t),t)
                else: c.titles[t]=deepcopy(v)
            else:
                # Preserve validated rule attributes not covered by the review window.
                for a in v.attributes:
                    if any(x.kind==a.kind and x.evidence==a.evidence for x in c.titles[t].attributes):continue
                    if any(x.kind!=a.kind and x.evidence==a.evidence for x in c.titles[t].attributes):
                        c.event('rule_attribute','attribute_conflict',a.to_dict(),owner=t)
                    else:c.titles[t].attributes.append(deepcopy(a))
    pending={tuple(x['h']) for x in c.located if x.get('h') and x['stage'] in ('rejected','review')}
    candidates=[]
    blocked=set()
    decisions={}
    def hold(h,m,reason,others):
        if m['scope']:blocked.add(m['scope'])
        key=(m['h'],m['owner'])
        if key in decisions:return
        decisions[key]=reason
        c.event('conflict',reason,dict(origin='unresolved_conflict',claim=m,other=others),m['h'],owner=m['owner'])
    def keep(h,claim,origin):
        candidates.append((h,claim,origin))
    for h,m in model:
        rivals=[r for _,r in rule if intersects(m['h'],r['h'])]
        errors=[v for r in rivals if (v:=disagreement(m,r))]
        if errors:hold(h,m,errors[0],rivals)
        elif m in rivals:keep(h,m,'rules_model_agreement')
        elif policy=='agreement':hold(h,m,'no_complete_agreement',rivals)
        else:keep(h,m,'model_recovered')
    for h,r in rule:
        if any(intersects(m['h'],r['h']) for _,m in model):continue
        if policy not in ('fill','local'):
            hold(h,r,'rule_only',[])
        elif r['owner'] not in c.titles or any(r['owner'][1]<=t[0]<r['h'][1] for t in c.titles):
            hold(h,r,'unmatched_rule_title',[])
        elif any(intersects(x,r['h']) for x in pending):
            hold(h,r,'model_uncertain_at_rule',[])
        else:
            keep(h,r,'rules' if policy=='local' else 'rule_recovered')
    # Omissions, withheld occurrences and interleaved conflicting rows cannot silently shrink a group.
    complete=defaultdict(set)
    for _,m,_ in candidates:
        if m['scope']:complete[m['scope']].add(m['h'])
    for _,m,_ in candidates:
        if m['scope'] and sorted(complete[m['scope']])!=m['members']:
            blocked.add(m['scope'])
    c.herbs=[]
    for h,m,origin in candidates:
        if m['scope'] in blocked:
            hold(h,m,'incomplete_group_after_fusion',[])
            continue
        if (m['h'],m['owner']) in decisions:continue
        c.herbs.append(h)
        c.meta.setdefault(h.occurrence_id,dict(operation='加' if h.condition else ''))['origin']=origin
        c.event('fusion',origin,m,m['h'],status='confirmed',owner=m['owner'])
    return c


def _heading_evidence(c,where):
    from .planning import HEADING
    title=c.text(where)
    for b in c.l.blocks:
        left=b['offset']
        if not left<=where[0]<where[1]<=left+len(b['text']):continue
        prefix=c.raw[left:where[0]]
        if prefix and not re.fullmatch(r'(?:第?[一二三四五六七八九十百]{1,5}|附方|又方)',prefix):
            return False
        return bool(HEADING.fullmatch(title) and (b['text'].endswith(title) or
                    any(left+seg[3]==where[1] for seg in b['segments']) or
                    c.raw.startswith(('治','療','主治','能','疗'),where[1])))
    return False


def _filled_span(c,m):
    """A contiguous, collectively marked sequence can refute a rival with an internal hole."""
    if not m['scope'] or not m['members']: return False
    points=sorted(m['members'])
    if points[-1][1]!=m['scope'][0]: return False
    return all(x[1]==y[0] for x,y in zip(points,points[1:]))


def arbitrate(c,rules,policy):
    """F1 keeps grounded model claims. F2/F4 compare structural evidence per field."""
    from .fields import mark, apply_states
    if policy not in ('F1','F2','F4') or c.stage<4: raise ValueError('unsupported field policy')
    if policy=='F1' and rules is None: return c
    old=rules_to_cards(c.l,rules,'v3',c)
    rule=facts(old)
    model=facts(c)
    for change in old.amendments:
        c.amendments.append(dict(change,source='rules'))
    for h,m in model:
        meta=c.meta[h.occurrence_id]
        # A different member's dose may have been demoted already. Compare the
        # original grounded boundary evidence, never shrink a group to its survivors.
        if m['scope']:
            claims={x['members'] for x in c.group_claims if x['scope']==m['scope'] and
                    x['title']==m['owner'] and m['h'] in x['members']}
            if len(claims)==1: m['members']=list(next(iter(claims)))
        rivals=[r for _,r in rule if intersects(m['h'],r['h'])]
        decisions=[]
        for r in rivals:
            if r==m: continue
            def consider(kind,field,prefer=False):
                choice='model_priority' if policy=='F1' else 'verified_model' if prefer else 'review'
                if choice=='review':
                    mark(meta,field,kind)
                decisions.append(dict(field=field,reason=kind,action=choice))
            if m['owner']!=r['owner']:
                # A prior anchor cannot extend through a verified, physically separate new heading.
                anchored=(r['owner'][1]<=m['owner'][0] and _heading_evidence(c,m['owner']) and
                          m['owner'] in c.owned_titles and not any(m['owner'][1]<=t[0]<m['h'][0] for t in c.titles))
                consider('owner_conflict','owner',anchored)
            complete=(_filled_span(c,m) and m['scope']==r['scope'] and not _filled_span(c,r)
                      and all(any(a<=x<z<=b for a,b in m['members']) for x,z in r['members']))
            if m['h']!=r['h']:
                consider('boundary_conflict','herb',complete and m['h'][0]<=r['h'][0]<r['h'][1]<=m['h'][1])
            if (m['role'],m['c'])!=(r['role'],r['c']): consider('condition_conflict','condition')
            if (m['status'],m['d'])!=(r['status'],r['d']):
                consider('dose_conflict','dose',bool(m['d'] and not r['d'] and m['status']=='已识别'))
            if m['scope']!=r['scope']:
                consider('scope_conflict','shared',bool(_filled_span(c,m) and not r['scope'] and m['d']==r['d']))
            elif m['members']!=r['members']:
                consider('membership_conflict','members',complete)
            if m['p']!=r['p'] and r['p']:
                consider('processing_conflict','processing')
            elif m['p'] and not r['p']:
                consider('independent_processing','processing',True)
        meta.update(origin='rules_model_agreement' if m in rivals and not decisions else 'model_checked' if rivals else 'model_recovered',
                    arbitration=decisions)
        apply_states(h,meta)
        if decisions:
            c.event('conflict','field_arbitration',dict(model=m,rules=rivals,decisions=decisions),
                    m['h'],owner=m['owner'],status='review' if any(x['action']=='review' for x in decisions) else 'confirmed')
    for h,r in rule:
        if not any(intersects(m['h'],r['h']) for _,m in model):
            # A model omission is distinct from an explicit disagreement. Only
            # source-verified local fallback can add rule-only rows automatically.
            c.event('rule_candidate','rule_only',dict(r,eligible_anchor=r['owner'] in c.owned_titles,
                complete_amount=bool(r['d']),verified_rule=True),r['h'],owner=r['owner'])
    return c

