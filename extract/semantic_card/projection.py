"""Use existing FormulaInstanceRecord/SharedHerbRecord for both tables and graph."""
from __future__ import annotations

from dataclasses import dataclass, field
from copy import deepcopy

from app.schemas import Entity, Triple, GraphNode, source_hash_of
from extract.formula_card_adapter import derive_outputs_from_records, derive_graph_from_records
from extract.formula_card_extraction import EvidenceSpan
from extract.formula_tables import text_formula_tables
from graph.build import build_graph
from ocr.normalize import normalize_text


@dataclass
class SequenceSpan(EvidenceSpan):
    """The inherited span is always the first true fragment, never a fictitious box."""
    rest: list[EvidenceSpan] = field(default_factory=list)


def span(layout,ab):
    if not ab: return None
    head,*rest=layout.evidence(ab)
    return SequenceSpan(**head.to_dict(),rest=rest) if rest else head


def expand(ev):
    if not ev: return []
    x=ev.to_dict() if isinstance(ev,EvidenceSpan) else dict(ev)
    rest=x.pop('rest',[])
    return [x,*rest]


def evidence(ev):
    return [p for s in ev for p in expand(s)]


def source(layout,ev):
    if not ev: return None
    loc=[]
    for s in expand(ev):
        b=layout.blocks[layout.by_ref[s['block_ref']]]
        seg=next(x for x in b['segments'] if x[2]<=s['start']<s['end']<=x[3])
        lo,hi=layout.point(s)
        loc.append(dict(**s,text=s['quote'],block_raw_range=[s['start'],s['end']],raw_range=[lo,hi],
                        normalized_range=[lo,hi],mapping_precision='char',segment_id=seg[0],
                        segment_type=seg[1],page_no=b['page_no']))
        if layout.ocr:
            rec=b['segment_provenance'][int(seg[0][1:])-1]
            loc[-1].update(source_type='ocr',conf=b['conf'],unknown_confidence=b['unknown_confidence'],
                           segment_conf=rec.get('conf',rec.get('confidence')),segment_bbox=rec.get('bbox'),
                           group_id=seg[4],half_order=b['half_order'],reading_order=b['original_order'],
                           segment_status=rec.get('status','unknown'),ocr_block_ref=rec.get('source_block',b['block_ref']),
                           ocr_line_id=rec.get('line_id',b['line_id']),ocr_region_id=rec.get('region_id'),
                           ocr_baseline_differs=b['text_original']!=b['text'])
    text=''.join(x['text'] for x in loc)
    return dict(text=text,text_norm=normalize_text(text),sources=loc,
                normalized_range=[loc[0]['raw_range'][0],loc[-1]['raw_range'][1]])


def edge(head,kind,tail,subject,obj,entry,qualifier='',cond=None):
    ss,os=expand(subject),expand(obj)
    mark=normalize_text(tail)
    entity=Entity(page_id=obj.page_id,bbox=obj.bbox,line_id=obj.line_id,block_ref=obj.block_ref,
                  quote=obj.quote,source_hash=obj.source_hash,name=mark,value=tail,type=kind,
                  extractor='formula_card',is_demo=False,entry_id=entry,evidence=os)
    rel=Triple(page_id=obj.page_id,bbox=obj.bbox,line_id=obj.line_id,quote=obj.quote,
               source_hash=obj.source_hash,head=normalize_text(head),relation=kind,tail=mark,
               evidence_refs=list(dict.fromkeys(x['block_ref'] for x in os)),
               subject_rule='same_line' if obj.block_ref==subject.block_ref else 'carry',
               is_demo=False,entry_id=entry,qualifier=qualifier,subject_evidence=ss,
               relation_evidence=os,condition_evidence=expand(cond))
    return entity,rel


def project(layout,formulas,herbs,audit,aux,metadata,*,field_mode=False):
    # The v2 adapter supplies the original table shape, subject rules, dose status
    # and entry identities. Expand evidence before the final grid and graph.
    derived=derive_outputs_from_records(layout.ident,formulas,herbs,layout.app_blocks,is_demo=False)
    tables=derived['formula_extraction']
    entities,triples=derived['entities'],derived['triples']
    isolated=[]
    disputed=set()
    if field_mode:
        disputed={f.entry_id for f in formulas if any(layout.requires_review(layout.point(x)) for x in expand(f.evidence))}
        # Table rows are never filtered on review status. Only verified ownership and
        # composition can enter the graph adapter, which otherwise assumes both.
        connected=[]
        for h in herbs:
            st=metadata[h.occurrence_id]['field_states']
            if all(st[k]=='confirmed' for k in ('herb','position','type','owner','composition','role')):
                connected.append(h)
            elif all(st[k]=='confirmed' for k in ('herb','position','type')):
                isolated.append(h)
        entities,triples=derive_graph_from_records([f for f in formulas if f.entry_id not in disputed],connected,is_demo=False)
        for h in isolated:
            proof=h.herb_evidence
            entities.append(Entity(page_id=proof.page_id,bbox=list(proof.bbox),line_id=proof.line_id,
                          block_ref=proof.block_ref,quote=proof.quote,source_hash=proof.source_hash,
                          name=h.herb_name,value=h.raw_herb,type='药材',entry_id='',extractor='formula_card',
                          is_demo=False,evidence=[proof.to_dict()]))
    for e in entities:
        e.evidence=evidence(e.evidence)
    for t in triples:
        for key in ('subject_evidence','relation_evidence','condition_evidence'):
            setattr(t,key,evidence(getattr(t,key)))
        t.evidence_refs=list(dict.fromkeys(x['block_ref'] for x in t.relation_evidence))
    by_row={h.occurrence_id:h for h in herbs}
    by_entry={f.entry_id:f for f in formulas}
    for f in tables['formulas']:
        rec=by_entry[f['entry_id']]
        cue=source(layout,rec.evidence)
        f.update(page_id=rec.evidence.page_id,page_no=cue['sources'][0]['page_no'],start_cue=cue,attributes=[],
                 auxiliary=aux.get(rec.entry_id,[]))
        f['name_field']['source']=cue
        if rec.entry_id in disputed:
            f['name_field'].update(status='待核',review_reason='ocr_review')
        for a in rec.attributes:
            f['attributes'].append(dict(kind=a.kind,value=a.text,raw_text=a.raw_text,evidence=expand(a.evidence)))
            if a.kind=='别名':
                ent,rel=edge(rec.formula_name,a.kind,a.text,rec.evidence,a.evidence,rec.entry_id)
                entities.append(ent)
                triples.append(rel)
        comp={}
        for row in f['rows']:
            h=by_row[row['occurrence_id']]
            for k in ('herb','dose','processing','condition'):
                if row.get(k) is None: continue
                loc=source(layout,getattr(h,k+'_evidence'))
                row[k]['source']=loc
                for part in (loc or {}).get('sources',[]):
                    comp[tuple(part['raw_range'])]=part
            row.update(source_page_id=h.herb_evidence.page_id,
                       source_page_no=row['herb']['source']['sources'][0]['page_no'],
                       shared_group_id=h.shared_group_id,
                       shared_source=source(layout,h.shared_dose_evidence),
                       **metadata.get(h.occurrence_id,{}))
            if field_mode:
                st=row['field_states']
                row['ownership_status']='已识别' if st['owner']=='confirmed' else '待核'
                row['composition_status']='已识别' if st['composition']=='confirmed' else '待核'
                if st['herb']!='confirmed':
                    row['herb'].update(status='待核',value='待核')
                for name in ('condition','processing'):
                    if st[name]=='review' or (name=='processing' and st['processing_owner']=='review'
                                             and st['processing']!='not_recorded'):
                        row[name]=dict(value='待核',status='待核',source=None)
                    elif row.get(name): row[name]['status']='已识别'
            if h.processing_evidence and h.processing:
                ent,rel=edge(h.herb_name,'炮制',h.processing,h.herb_evidence,h.processing_evidence,
                             h.entry_id,h.condition,h.condition_evidence)
                entities.append(ent)
                triples.append(rel)
        parts=[comp[k] for k in sorted(comp)]
        raw=''.join(p['text'] for p in parts)
        f['composition']=dict(text=raw,text_norm=normalize_text(raw),sources=parts,
                              normalized_range=([min(comp)[0],max(comp)[1]] if comp else []))
        for row in f['rows']:
            if 'evidence_context' in row['dose']:
                row['dose']['evidence_context']=deepcopy(f['composition'])
    grids,suppressed=text_formula_tables(tables,[],layout.app_blocks,False)
    if suppressed: raise ValueError('unexplained table suppression')
    graph=build_graph(triples,entities)
    if field_mode:
        for h in isolated:
            proof=h.herb_evidence
            graph.nodes.append(GraphNode(id='mention-'+source_hash_of(layout.ident,h.occurrence_id),
                              label=h.herb_name,type='药材',entry_id='',page_id=proof.page_id,
                              source_hash=proof.source_hash,is_demo=False))
        graph.stats['node_count']=len(graph.nodes)
        graph.stats['isolated_mentions']=len(isolated)
        if isolated: graph.is_demo=False
        graph.stats['note']='古籍语义研究旁路，字段待核仅供复核，未写入正式图谱'
    records=dict(formulas=[f.to_dict() for f in formulas],herbs=[h.to_dict() for h in herbs])
    if layout.ocr:
        records['ocr_sources']={b['block_ref']:{k:deepcopy(b[k]) for k in
             ('page_id','line_id','col_id','page_no','half_order','original_order','conf','unknown_confidence',
              'text_original','text','bbox','segment_provenance','ocr','offset')} for b in layout.blocks}
    if field_mode:
        records['fields']={oid:deepcopy(metadata[oid]) for oid in by_row}
    return dict(id=layout.ident,formulas=tables['formulas'],entities=[x.to_dict() for x in entities],
                triples=[x.to_dict() for x in triples],tables=grids,graph=graph.to_dict(),
                records=records,
                unresolved=[x for x in audit if x['status']!='confirmed'],audit=audit)
