"""Additive review contract. The research graph never doubles as a release feed."""
from __future__ import annotations

from copy import deepcopy

from ..semantic_card.protocol import fingerprint
from .anchors import inside, literal, obj, pos, proof, scan, string
from .coverage import inspect_window
from .groups import full_span
from .verification import box, verified

VERSION = 'primary-workbench-1.0'
POST_FIELDS = ('formula_intervals','owner_candidates','ownership_gaps')
FIELDS = {'h':'herb','d':'dose','p':'processing','c':'condition'}
TITLE = {'title_attribute_overlap','repeated_isolated_prefix_conflict',
         'title_scope_requires_review','title_source_review'}


def _closed_publication():
    return dict(status='approval_required',formulas=[],triples=[],graph=dict(nodes=[],edges=[]))


def _review_digest(doc):
    """Detect edits between compilation and display. This is not an approval token."""
    refs = [[r['window'],r['request_id'],r['status'],r['document_hash']] for r in doc['raw_responses']]
    extra = []
    if doc.get('compiler_version') == '2.0':
        if not all(isinstance(doc.get(k),list) for k in POST_FIELDS):
            raise ValueError('missing compiler metadata')
        extra.append([doc['compiler_version'],{k:doc[k] for k in POST_FIELDS}])
    elif any(k in doc for k in POST_FIELDS) or 'compiler_version' in doc:
        raise ValueError('inconsistent compiler metadata')
    return fingerprint([refs]+extra+[doc[k] for k in (
        'id','text_hash','layout_hash','source_version','dependency_version','formulas',
        'formula_sources','unplaced','pending_titles','coverage','review_tickets','verified_regions','publication',
        'semantic_verified','text_verified','publish_approved')])


def _location(layout, ev):
    """A box describes a real segment or column, never a guessed character box."""
    start,end = layout.point(ev)
    b = layout.blocks[layout.by_ref[ev['block_ref']]]
    lo,hi = start-b['offset'],end-b['offset']
    segment = next((i for i,s in enumerate(b['segments']) if inside((lo,hi),s[2:4])),None)
    segment_box = None
    if layout.ocr and segment is not None:
        segment_box = box(b['segment_provenance'][segment].get('bbox'))
    bbox = segment_box or box(b.get('bbox'))
    precision = 'segment' if segment_box else 'column' if bbox else 'unavailable'
    if layout.compiler_version == '2.0' and bbox and not segment_box:
        precision = b.get('ocr',{}).get('precision') or precision
    return dict(page_id=b['page_id'],page_no=b['page_no'],block_ref=b['block_ref'],
                start=lo,end=hi,quote=literal(layout,(start,end)),bbox=bbox,
                precision=precision,
                text_verified=verified(layout,(start,end)))


def _unique(locations):
    return list({(x['page_id'],x['block_ref'],x['start'],x['end']):x for x in locations}.values())


def _states(evidence, dependency):
    return dict(text_verified=bool(evidence) and all(p['text_verified'] for p in evidence),
                semantic_verified=False,publish_approved=False,dependency_version=fingerprint(dependency))


def _tickets(version):
    pending = {}

    def add(kind, reasons, evidence, *, fid=None, gid=None, rows=(), edges=(), key=None, high=False):
        identity = kind,fid,gid,key
        ticket = pending.setdefault(identity,dict(
            ticket_id='ticket-'+fingerprint([version,identity])[:24],risk_type=kind,
            risk_reason=reasons[0],risk_reasons=[],formula_id=fid,group_id=gid,
            affected_rows=[],affected_edges=[],evidence=[],priority='high' if high else 'normal'))
        for field,values in [('affected_rows',rows),('affected_edges',edges),('risk_reasons',reasons)]:
            ticket[field] = list(dict.fromkeys(ticket[field]+list(values)))
        ticket['evidence'] = _unique(ticket['evidence']+evidence)
        if high:
            ticket['priority'] = 'high'

    def finish():
        for t in pending.values():
            ev = t['evidence']
            primary = ev[0] if ev else {}
            t.update({k:primary.get(k) for k in ('page_id','block_ref','bbox')})
            t.update(affected_count=len(t['affected_rows']) or len(t['affected_edges']),
                     location_available=bool(primary.get('bbox')),
                     **_states(ev,[version,t['ticket_id'],t['affected_rows'],t['affected_edges'],ev]))
        return sorted(pending.values(), key=lambda t:(
            t['priority']!='high',-t['affected_count'],-len(t['affected_edges']),t['ticket_id']))

    return add,finish


def _field(layout,point):
    locations = [_location(layout,p) for p in proof(layout,point)]
    return dict(value=literal(layout,point) if point else None,
                evidence=locations,text_verified=verified(layout,point))


def _fragments(layout,window,citation):
    """Individually exact pointers for a reviewer, never a combined assertion."""
    result = []
    for quote in string(citation).split('|'):
        point = scan(layout,window,quote)['pos']
        if point:
            result.extend(dict(e,role='context_fragment') for e in _field(layout,point)['evidence'])
    return _unique(result)


def _row_fields(layout, card, row):
    fields = {'title':_field(layout,card['title']['pos'])}
    for code,name in FIELDS.items():
        if code in row['fields']:
            fields[name] = _field(layout,pos(row,code))
            if row['fields'][code].get('match_method'):
                fields[name]['match_method'] = row['fields'][code]['match_method']
    if row.get('operation_evidence'):
        fields['operation'] = _field(layout,row['operation_evidence'])
    if row.get('group') and 'd' in row['fields']:
        fields['shared'] = _field(layout,full_span(row['fields']['d']))
    return fields


def _group_id(fid,card,row,fields):
    group = row.get('group') or {}
    ref = string(obj(row['raw']).get('d'))
    if not group and not row.get('listed') and not ref.startswith('@'):
        return None
    anchor = fields.get('shared',{}).get('evidence')
    if not anchor:
        listed = row.get('listed') or [group]
        anchor = [card['win'],card['idx'],listed[0].get('i') or ref]
    return 'share-'+fingerprint([fid,anchor])[:20]


def attach_workbench(layout, cards, responses, doc):
    """Rebuild decisions from evidence on every replay. No cached approvals are read."""
    version = fingerprint([VERSION,doc['strategy'],layout.source_version,layout.check_log,
                           [[r['window'],r['status'],r['document_hash']] for r in doc['raw_responses']],
                           doc['changes']])
    if layout.compiler_version == '2.0':
        doc['compiler_version'] = layout.compiler_version
        # Owner suggestions have no formula rows or graph edges. Only an
        # unpublishable issue references them, once per uncovered interval.
        by_title = {}
        for form in doc['formulas']:
            points = [layout.point(e) for e in form['name_field']['source']['sources']]
            by_title[points[0][0],points[-1][1]] = form['entry_id']
        for candidate in doc['owner_candidates']:
            candidate['formula_id'] = by_title[candidate['title_range']]
            candidate['evidence'] = [_location(layout,e) for e in candidate['evidence']]
        version = fingerprint([version, layout.compiler_version, {k:doc[k] for k in POST_FIELDS}])
    add,finish = _tickets(version)
    doc.update(contract=VERSION,primary_version='5.5',source_version=layout.source_version,dependency_version=version,
               verified_regions=layout.check_log,rejected_verifications=layout.rejected,
               publication=_closed_publication(),
               text_verified=verified(layout,(0,len(layout.raw))),semantic_verified=False,publish_approved=False)
    doc['graph']['stats']['publish_approved'] = False
    doc['coverage'] = []
    doc['pending_titles'] = []
    for w,reply in responses:
        cov = inspect_window(layout,w,reply)
        doc['coverage'].append({k:v for k,v in cov.items() if k!='contacts'})
        if cov['review']:
            reason = (reply.get('status') or 'failed') if cov['state']=='failed' else cov['reason']
            add('coverage',[reason],
                _field(layout,cov['span'])['evidence'],key=tuple(w),high=cov['priority']=='high')

    by_source = {(tuple(c['win']),c['idx']):c for c in cards}
    form_ids = {}
    for f in doc['formulas']:
        fid = f['entry_id']
        title = [_location(layout,x) for x in f['name_field']['source']['sources']]
        for src in doc['formula_sources'][fid]:
            form_ids[tuple(src['window']),src['index']] = fid
        risk = f.get('title_risk',{})
        title_reasons = list(risk.get('signals',[]))
        f['title_evidence'] = title
        f['pending_attributes'] = []
        f.update(_states(title,[version,fid,title,risk]))
        f['title_text_verified'] = f['text_verified']
        all_evidence = list(title)
        blocked = []
        for i,a in enumerate(f['attributes']):
            ev = [_location(layout,p) for p in a['evidence']]
            a.update(edge_id=fid+'/a/'+str(i),locations=ev,**_states(ev,[version,fid,a['kind'],ev]))
            all_evidence.extend(ev)
        for out in f['rows']:
            oid = out['occurrence_id']
            idx,j = out['raw_index']
            card = by_source[tuple(out['window']),idx]
            row = card['rows'][j]
            fields = _row_fields(layout,card,row)
            ev = _unique([p for v in fields.values() for p in v['evidence']])
            all_evidence.extend(ev)
            gid = _group_id(fid,card,row,fields)
            slots = ['owner','dose']+[k for k in ('processing','condition','operation','shared') if k in fields]
            links = {k:oid+'/'+k for k in slots}
            out.update(located_fields=fields,candidate_group_id=gid,candidate_edges=links,
                       cross_half_leaf=len({x['page_id'] for x in title+fields['herb']['evidence']})>1,
                       review_state='review' if out['review_fields'] else 'evidence_checked',
                       **_states(ev,[version,fid,gid,fields,row.get('member_positions'),row['group'],row['holds']]))
            if not all(x['evidence'] for x in fields.values()):
                out['text_verified'] = False
            for field,reason in row['holds']:
                if reason in TITLE:
                    title_reasons.append(reason)
                    blocked.append(oid)
                    continue
                if reason=='group_scope_not_proven' and risk.get('high'):
                    continue
                if gid and field in ('members','shared','dose','d','g'):
                    add('shared_dose',[reason],fields.get('shared',{}).get('evidence',[])+ev,
                        fid=fid,gid=gid,rows=[oid],edges=[links['dose']]+([links['shared']] if 'shared' in links else []),
                        high=True)
                else:
                    tag = FIELDS.get(field,field)
                    issue = fields.get(tag,fields['herb'])['evidence']
                    edge = links.get(tag,links['owner'])
                    add('ingredient',[reason],issue+ev,fid=fid,rows=[oid],edges=[edge],key=oid)
        if title_reasons:
            if 'repeated_isolated_prefix_conflict' in title_reasons:
                title_reasons.insert(0,'repeated_isolated_prefix_conflict')
            affected = [r for r in f['rows'] if r['occurrence_id'] in blocked or risk.get('high') or not blocked]
            edges = [r['candidate_edges']['owner'] for r in affected]
            add('title_boundary',title_reasons,title,fid=fid,rows=[r['occurrence_id'] for r in affected],
                edges=edges,high=bool(blocked or risk.get('high')))
        f['text_verified'] = all(x['text_verified'] for x in all_evidence) and all(
            r['text_verified'] for r in f['rows'])

    by_fid = {f['entry_id']:f for f in doc['formulas']}
    for event in doc['unresolved']:
        kind = event['kind']
        if kind in ('ingredient','title_boundary','unresolved_window'):
            continue
        source = tuple(event['window']),event['formula']
        fid = form_ids.get(source)
        if kind=='unplaced':
            oid = 'pending-'+fingerprint([source,event['row']])[:20]
            ev = [_location(layout,x) for field in event['fields'].values()
                  for x in proof(layout,field['pos'])]
            event.update(occurrence_id=oid,locations=ev,candidate_edges={'owner':oid+'/owner'},
                         **_states([],[version,oid,ev]))
            add('unplaced',[event['reason']],ev,fid=fid,rows=[oid],edges=[oid+'/owner'],key=oid)
        elif kind=='attribute' and fid:
            atom = event['atom']
            ev = _field(layout,atom['pos'])['evidence']
            original = event['candidate']
            hints = [] if ev else _fragments(layout,event['window'],obj(original).get('q'))
            attr_id = fid+'/pending/'+fingerprint([original,atom['value']])[:16]
            by_fid[fid]['pending_attributes'].append(dict(
                edge_id=attr_id,candidate=original,locations=ev,context_locations=hints,reason=event['reason'],
                **_states(ev,[version,attr_id,ev])))
            if by_fid[fid].get('title_risk',{}).get('high'):
                add('title_boundary',[event['reason']],ev or hints,fid=fid,edges=[attr_id],high=True)
            else:
                add('attribute',[event['reason']],ev or hints,fid=fid,edges=[attr_id],key=fingerprint(original))
        elif kind=='title':
            doc['pending_titles'].append(dict(candidate=event['candidate'],request_id=event['request_id'],
                window=event['window'],reason=event['reason'],**_states([],[version,source])))
            add('unlocated_title',[event['reason']],[],key=source,high=True)
        elif kind=='group':
            g = event['detail']
            existing = [r for r in by_fid.get(fid,{}).get('rows',[])
                        if (tuple(r['window']),r['raw_index'][0])==source and r['raw_index'][1] in g['members']]
            gids = {r['candidate_group_id'] for r in existing if r['candidate_group_id']}
            gid = next(iter(gids)) if len(gids)==1 else 'share-'+fingerprint([source,g['index']])[:20]
            loc = _field(layout,full_span(g['field']) or g['field']['pos'])['evidence']
            add('shared_dose',g['errors'],loc,fid=fid,gid=gid,high=True,
                rows=[r['occurrence_id'] for r in existing],edges=[r['candidate_edges']['dose'] for r in existing])
    for c in cards:
        fid = form_ids.get((tuple(c['win']),c['idx']))
        for gap in c.get('suggestions',[]):
            add('unassigned_amount',[gap['reason']],[_location(layout,x) for x in gap['evidence']],
                fid=fid,key=tuple(gap['position']))
    for candidate in doc.get('owner_candidates',()):
        add('owner_candidate',['uncovered_target'],candidate['evidence'],fid=candidate['formula_id'],
            rows=[candidate['id']],key=tuple(candidate['target']['window']),high=True)
    doc['review_tickets'] = finish()
    doc['review_digest'] = _review_digest(doc)


def workbench_view(document):
    """A display projection. Deliberately exclude the candidate graph and compiled exports."""
    if document.get('contract')!=VERSION:
        raise ValueError('unsupported review contract')
    if (document.get('publication')!=_closed_publication()
            or document.get('review_digest')!=_review_digest(document)
            or any(fingerprint(r.get('document'))!=r['document_hash'] for r in document['raw_responses'])):
        raise ValueError('changed review snapshot: replay required')
    keys = ('id','contract','primary_version','schema','strategy','status','text_hash','layout_hash','source_version',
            'dependency_version','text_verified','semantic_verified','publish_approved','ocr_text_only',
            'verified_regions','rejected_verifications','unverified_regions','image_review_required','coverage','degraded',
            'review_tickets','publication','unplaced','pending_titles','formula_sources','review_digest','compiler_version') + POST_FIELDS
    view = {k:deepcopy(document[k]) for k in keys if k in document}
    view['response_refs'] = [{k:r.get(k) for k in ('request_id','document_hash','window','status')}
                              for r in document['raw_responses']]
    view['formulas'] = []
    for form in document['formulas']:
        item = {k:deepcopy(v) for k,v in form.items()
                if k not in ('rows','composition','start_cue','name','name_field')}
        item['original_title'] = form['name_field']['value']
        item['rows'] = []
        for row in form['rows']:
            fields = ('occurrence_id','request_id','raw_index','candidate','group','operation',
                      'role','located_fields','candidate_edges','candidate_group_id','cross_half_leaf',
                      'field_states','field_reasons','warnings','review_state','ownership_status',
                      'composition_status','text_verified','semantic_verified','publish_approved',
                      'dependency_version','changes')
            entry = {k:deepcopy(row[k]) for k in fields}
            entry['dose_status'] = row['dose']['status']
            item['rows'].append(entry)
        view['formulas'].append(item)
    return view
