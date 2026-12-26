"""One projection from the project's shared records, plus a separate review queue."""
from __future__ import annotations

from collections import Counter,defaultdict
from copy import deepcopy
import re

from app.schemas import source_hash_of
from extract.formula_card_extraction import FormulaInstanceRecord, FormulaAttributeRecord, SharedHerbRecord
from ocr.normalize import normalize_text
from ..semantic_card.fields import apply_states, mark, CONFIRMED, ABSENT, UNKNOWN
from ..semantic_card.projection import project, span, expand
from ..semantic_card.protocol import Attribute, fingerprint
from .anchors import amounts, NEGATIVE_END, VERSION, inside, intersects, literal, obj, pos, proof, string
from .assist import FORM_SUFFIX
from .decode import active, block, target
from .groups import full_span
from .workbench import attach_workbench


def diagnostic(card, row, kind, status, reason, **extra):
    return dict(kind=kind,status=status,reason=reason,request_id=card['request'],
                window=card['win'],formula=card['idx'],title=card['title']['q'],
                row=row['idx'] if row else None, **extra)


def metadata(layout, card, row):
    raw = obj(row['raw'])
    group = row['group']
    p,c = pos(row,'p'),pos(row,'c')
    negative = row['state']=='missing'
    fields = dict(herb=CONFIRMED,position=CONFIRMED,type=CONFIRMED,canonical=UNKNOWN,
        owner=CONFIRMED,composition=CONFIRMED,role=CONFIRMED,
        operation=CONFIRMED if raw.get('op') or raw.get('c') else ABSENT,
        condition=CONFIRMED if c else ABSENT,processing=CONFIRMED if p else ABSENT,
        processing_owner=CONFIRMED if p else UNKNOWN,
        dose=ABSENT if negative else CONFIRMED,dose_owner=UNKNOWN if negative else CONFIRMED,
        shared=CONFIRMED if group else UNKNOWN,members=CONFIRMED if group else UNKNOWN)
    result = dict(field_states=fields,field_reasons={},review_fields=[],origin='model',
        source='deepseek_primary',request_id=card['request'],operation=string(raw.get('op')),
        operation_evidence=proof(layout,row.get('operation_evidence')),
        formula_ref=string(obj(card['raw']).get('id')),ingredient_ref=row['id'],
        group_reference=row.get('group_key') or string((group or {}).get('i')),
        candidate=row['raw'],candidate_evidence={k:proof(layout,v['pos']) for k,v in row['original_fields'].items()},
        raw_index=[card['idx'],row['idx']],raw_title=obj(card['raw']).get('t'),group=group,
        issues=row['issues'],warnings=row['warnings'],changes=row['changes'],uncertainty=row['uncertainty'],
        errors={k:e['error'] for k,e in row['original_fields'].items() if e['error']},
        evidence_policy=VERSION,window=card['win'])
    for field,reason in row['holds']:
        mark(result,field,reason)
    if fields['composition']!='confirmed':
        mark(result,'dose','composition_unresolved')
        if p:
            mark(result,'processing','composition_unresolved')
    return result


def herb_record(layout, formula, card, row, meta):
    h,p,c,d = (pos(row,k) for k in ('h','p','c','d'))
    shared = bool(row['group'])
    group = full_span(row['fields']['d']) if shared and d else None
    val = literal(layout,d)
    name = literal(layout,h)
    condition = literal(layout,c)
    negative = bool(row['absence'])
    oid = 'mention-'+source_hash_of(layout.ident,formula.entry_id,str(h),str(card['win']),
                                   str(card['idx']),str(row['idx']))
    rec = SharedHerbRecord(oid,formula.entry_id,formula.formula_name,name,normalize_text(name),span(layout,h),
        processing=literal(layout,p),processing_evidence=span(layout,p),
        condition=condition,raw_condition=condition,condition_evidence=span(layout,c),
        raw_dose=val,resolved_dose=val,dose_mode='shared' if shared else 'explicit' if d else 'missing',
        dose_status='已识别' if d else '原文未载' if negative else '待核',
        dose_evidence=span(layout,d),absence_basis='明示未载且闭合范围内无反证' if negative else '',
        absence_evidence=row['absence'],shared_group_id=(
            'group-'+source_hash_of(layout.ident,formula.entry_id,str(group),str(d)) if shared and group else ''),
        shared_dose_expr=literal(layout,group),shared_dose_evidence=span(layout,group),
        role='addition' if c else 'base',herb_candidate_source='model',dose_candidate_source='model')
    apply_states(rec,meta)
    return rec


def skip_row(layout,card,row,why):
    h = row['fields']['h']
    index = block(h['q'])
    if h['pos']:
        page = layout.evidence(h['pos'])[0].page_id
    else:
        page = layout.blocks[index if index is not None and index<len(layout.blocks) else card['win'][1]]['page_id']
    return diagnostic(card,row,'unplaced','review',why,source_page_id=page,fields=row['fields'],
                      candidate=row['raw'],issues=row['issues'],changes=row['changes'],
                      warnings=row['warnings'],holds=row['holds'])


def verified_attribute(attr):
    try:
        Attribute.model_validate(attr['raw'])
    except (TypeError, ValueError):
        return False
    return bool(attr['text']['pos'] and not attr['text']['error'])


PRECEDING_BOUNDARY = re.compile(r'(?:又|另)[一壹]?方|附方|次方|方[名曰]')


def before_title(layout, cards, *, strict=False):
    """Label a pre-title attribute only when the book itself repeats this ordering."""
    candidates = set()
    occupied = set()
    for c in cards:
        occupied.add(c['title']['pos'])
        for r in c['rows']:
            occupied.update(x['pos'] for x in r['fields'].values())
    occupied.discard(None)
    for c in cards:
        t = c['title']['pos']
        if not t or not c['rows'] or c['holds'] or not FORM_SUFFIX.fullmatch(literal(layout,t)):
            continue
        for a in c['attrs']:
            if a['kind'] not in ('主治','功效') or not verified_attribute(a):
                continue
            q = a['text']['pos']
            if (q[1] != t[0] or not inside(q,c['visible']) or layout.requires_review(q) or
                    any(intersects(q,x) for x in occupied)):
                continue
            if any(intersects(q,other['text']['pos']) for oc in cards for other in oc['attrs']
                   if oc['title']['pos']!=t and other['text']['pos']):
                continue
            if strict:
                atoms = [x['pos'] for x in a['atoms']]
                if (layout.requires_review(t) or amounts(layout).search(literal(layout,q))
                        or PRECEDING_BOUNDARY.search(literal(layout,q))
                        or NEGATIVE_END.search(literal(layout,q))
                        or any(other['kind']!=a['kind'] and intersects(q,other['text']['pos'])
                               for oc in cards for other in oc['attrs'])
                        or any(not inside(p,q) for p in atoms)
                        or any(x[1] > y[0] for x,y in zip(atoms,atoms[1:]))):
                    continue
            candidates.add((t,q,a['kind']))
    return candidates if len({t[1] for t,q,k in candidates}) >= 2 else set()


def attach_attributes(layout,card,formula,stage,seen,aux,audit,preposed=()):
    t = card['title']['pos']
    for a in card['attrs']:
        bad = ''
        try:
            Attribute.model_validate(a['raw'])
        except (ValueError,TypeError):
            bad = 'attribute_schema'
        for atom in a['atoms']:
            if not target(layout,card['win'],atom):
                continue
            p = atom['pos']
            key = (formula.entry_id,a['kind'],p)
            reason = bad or atom['error'] or a['text']['error']
            if stage!='A4' and not inside(p,(t[1],card['limit'])):
                q = a['text']['pos']
                if (t,q,a['kind']) not in preposed or not inside(p,q):
                    reason = reason or 'attribute_outside_card'
            if layout.requires_review(p) or layout.requires_review(t):
                reason = reason or 'source_review'
            if card['holds']:
                reason = reason or 'card_uncertain'
            if reason:
                audit.append(diagnostic(card,None,'attribute','review',reason,candidate=a['raw'],atom=atom))
                continue
            if key in seen:
                audit.append(diagnostic(card,None,'attribute','confirmed','same_attribute_position',atom=atom))
                continue
            seen.add(key)
            value = literal(layout,p)
            formula.attributes.append(FormulaAttributeRecord(formula.entry_id,a['kind'],value,
                                                            a['text']['value'],span(layout,p)))
            aux[formula.entry_id].append(dict(kind=a['kind'],value=value,request_id=card['request'],
                original=a['raw'],evidence=proof(layout,p),raw_index=card['idx']))
            if p[1] <= t[0] and (t,a['text']['pos'],a['kind']) in preposed:
                aux[formula.entry_id][-1].update(rule='explicit_repeated_preposed_attribute',
                                               quote_evidence=proof(layout,a['text']['pos']))


def build(layout,cards,responses,*,stage,single,preposed=(),post=None):
    by_title = {}
    herbs,metas,audit,unplaced,changes,suggestions = [],{},[],[],[],[]
    seen_attrs,seen_claims = set(),set()
    aux = defaultdict(list)
    formula_sources = defaultdict(list)
    for c in cards:
        t = c['title']['pos']
        if not active(layout,c):
            continue
        changes.extend(c['changes'])
        suggestions.extend(c['suggestions'])
        f = obj(c['raw'])
        valid = bool(t) and f.get('kind')!='mention'
        if not valid:
            audit.append(diagnostic(c,None,'title','review',c['title']['error'] or 'mention',candidate=f))
        else:
            if t not in by_title:
                title = literal(layout,t)
                eid = 'entry-'+source_hash_of(layout.ident,layout.text_hash,str(t))
                by_title[t] = FormulaInstanceRecord(eid,normalize_text(title),title,
                                  f.get('kind')=='continuation',span(layout,t))
            formula = by_title[t]
            if c.get('title_risk') and not formula_sources[formula.entry_id]:
                risk = c['title_risk']
                audit.append(diagnostic(c,None,'title_boundary','review',risk['signals'][0],
                             entry_id=formula.entry_id,evidence=proof(layout,t),detail=risk))
            formula_sources[formula.entry_id].append(dict(request_id=c['request'],window=c['win'],
                index=c['idx'],original=f.get('t'),projected=c['title']['q'],changes=c['changes'],
                holds=c['holds'],warnings=c['warnings']))
            attach_attributes(layout,c,formula,stage,seen_attrs,aux,audit,preposed)
        for r in c['rows']:
            if not r['target']:
                continue
            changes.extend(r['changes'])
            h = pos(r,'h')
            # A repeated occurrence remains a pending prediction even on the minimal arm.
            if not valid or not h or (t,h) in seen_claims or r.get('duplicate'):
                reason = 'title_ungrounded' if not valid else 'herb_ungrounded' if not h else 'duplicate_occurrence'
                unplaced.append(skip_row(layout,c,r,reason))
                audit.append(unplaced[-1])
                continue
            seen_claims.add((t,h))
            meta = metadata(layout,c,r)
            rec = herb_record(layout,formula,c,r,meta)
            metas[rec.occurrence_id] = meta
            herbs.append(rec)
            audit.append(diagnostic(c,r,'ingredient','review' if meta['review_fields'] else 'confirmed',
                next(iter((name for k,name in r['holds'])),'grounded'),occurrence_id=rec.occurrence_id,
                reasons=meta['field_reasons'],warnings=r['warnings']))
        for g in c.get('group_audit',[]):
            if g['errors']:
                audit.append(diagnostic(c,None,'group','review',g['errors'][0],detail=g))
    for win,reply in responses:
        if not reply.get('document'):
            audit.append(dict(kind='unresolved_window',status='review',window=win,reason=reply.get('status'),
                              request_id=reply.get('request_id'),span=layout.bounds(win[1:3])))
    result = project(layout,[by_title[p] for p in sorted(by_title)],herbs,audit,aux,metas,field_mode=True)
    alarms = {e['entry_id']:e['detail'] for e in audit if e['kind']=='title_boundary'}
    for form in result['formulas']:
        if form['entry_id'] in alarms:
            risk = alarms[form['entry_id']]
            form['title_risk'] = risk
            if risk['high']:
                form['name_field'].update(status='待核',review_reason='title_boundary')
                form['name_status'] = '待核'
    result.update(mode='deepseek_primary',schema='single' if single else 'card-3.0',
                  strategy=stage,version=VERSION,text_hash=layout.text_hash,layout_hash=layout.layout_hash,
                  unplaced=unplaced,changes=changes,formula_sources=dict(formula_sources),suggestions=suggestions,
                  raw_responses=[dict(window=w,request_id=v.get('request_id'),cache_key=v.get('cache_key'),
                      status=v.get('status'),document=v.get('document'),document_hash=fingerprint(v.get('document')))
                      for w,v in responses],
                  input_row_count=sum(r['target'] for c in cards for r in c['rows']),
                  status='research_only',ocr_text_only=layout.ocr)
    if len(herbs)+len(unplaced)!=result['input_row_count']:
        raise ValueError('unaccounted prediction')
    if post:
        result.update(post)
    attach_workbench(layout,cards,responses,result)
    return result


def for_scoring(document):
    """Keep unplaceable predictions in the denominator without fabricating database records."""
    if not document.get('unplaced'):
        return document
    out = dict(document,formulas=list(document['formulas']))
    for i,event in enumerate(document['unplaced']):
        pending = dict(value='待核',status='待核',source=None)
        row = dict(source_page_id=event['source_page_id'],herb=pending,dose=pending,processing=None,
                   condition=None,composition_status='待核',role='review',request_id=event['request_id'],
                   review_fields=['owner','herb','composition','dose'],field_reasons={'herb':[event['reason']]},
                   raw_index=[event['formula'],event['row']],candidate=event['candidate'],source='unplaced')
        out['formulas'].append(dict(name_field=pending,entry_id='pending-'+str(i),rows=[row],
             page_id=row['source_page_id'],start_cue={'sources':[{'page_id':row['source_page_id'],'block_ref':''}]},
             attributes=[]))
    return out
