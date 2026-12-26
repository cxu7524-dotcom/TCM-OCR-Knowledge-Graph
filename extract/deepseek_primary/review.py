"""Merge a scoped re-reading with the first reply. Never drop a first-pass prediction."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import re

from .anchors import change, inside, intersects, obj, pos, string
from .groups import check_bindings,isolate_groups
from .risk import local_item
from .validate import adjudicate
from ..semantic_card.protocol import fingerprint
from ..semantic_card.layout import Layout


def rebase(tree,delta,count):
    """Move local B aliases back to the original columns. Reject escapes."""
    if isinstance(tree,list):
        return [rebase(v,delta,count) for v in tree]
    if isinstance(tree,dict):
        return {k:rebase(v,delta,count) for k,v in tree.items()}
    if isinstance(tree,str):
        def move(m):
            k = int(m[1])
            if not 1<=k<=count:
                return 'B0'  # necessarily fails exact grounding in the parent
            return 'B'+str(delta+k)
        return re.sub(r'(?<![A-Za-z\d])B([1-9]\d{0,6})(?=[.#:：])',move,tree)
    return tree


def identity(row):
    return (pos(row,'h'),pos(row,'c'),string(obj(row['raw']).get('op')))


def blockers(row,fields):
    return any(k in fields for k,why in row['holds'])


COMMON = {'h','herb','owner','composition','c','condition','role','operation','op'}
DOSE = {'dose','d','members','shared','dose_owner','g'}
PROCESS = {'processing','processing_owner','p'}


def eligible(target,review):
    if blockers(target,COMMON) or blockers(review,COMMON) or identity(target)!=identity(review):
        return False
    if obj(target['raw']).get('c') and not pos(target,'c'):
        return False
    return bool(pos(target,'h'))


def group_members(row,rows):
    if row['group'] is None:
        return {pos(row,'h')}
    d = pos(row,'d')
    return {pos(v,'h') for v in rows if v['group'] == row['group'] and pos(v,'d')==d}


def select_updates(base,second,risks,layout,*,pending_only,dose_only):
    current = defaultdict(list)
    for r in base['rows']:
        if r['target'] and pos(r,'h'):
            current[pos(r,'h')].append(r)
    proposed = defaultdict(list)
    for r in second['rows']:
        if r['target'] and pos(r,'h'):
            proposed[pos(r,'h')].append(r)
    amounts,preps = {},{}
    for risk in risks:
        h = tuple(risk['h'])
        if len(current[h])!=1 or len(proposed[h])!=1:
            continue
        row,new = current[h][0],proposed[h][0]
        if not eligible(row,new):
            continue
        d,p = pos(new,'d'),pos(new,'p')
        interval = (base['title']['pos'][1],base['limit'])
        topics = set(risk['topics'])
        allowed = (not pending_only or blockers(row,DOSE) or
                  (pos(row,'d')==d and group_members(row,base['rows'])==group_members(new,second['rows'])))
        if (allowed and new['state']=='positive' and inside(d,interval) and not blockers(new,DOSE)
                and not intersects(d,pos(row,'p')) and
                topics & {'membership','member_check','amount','citation','processing','transcription','condition'}):
            amounts[h] = row,new
        if (not dose_only and (not pending_only or blockers(row,PROCESS)) and inside(p,interval)
                and not blockers(new,PROCESS) and not intersects(p,pos(row,'d'))
                and topics & {'processing','citation','transcription'} and
                (pos(row,'p') or blockers(row,PROCESS))):
            preps[h] = row,new
    # An existing or replacement group is atomic. This also covers splits into
    # two smaller groups. The complete incidence component must be eligible.
    while True:
        invalid = set()
        for h,(row,new) in amounts.items():
            members = group_members(row,base['rows']) | group_members(new,second['rows'])
            if not members <= amounts.keys():
                invalid.add(h)
            d = pos(new,'d')
            for other in base['rows']:
                if pos(other,'h') not in amounts and pos(other,'d')==d:
                    invalid.add(h)
        if not invalid:
            break
        for h in invalid:
            amounts.pop(h)
    return amounts,preps,sorted(set(proposed)-{pos(x,'h') for x in base['rows']})


def merge_fields(layout,base,second,updates,kind,result):
    names = DOSE if kind=='d' else PROCESS
    for h,(row,new) in updates.items():
        original = pos(row,kind)
        final = pos(new,kind)
        old_group = row['group'] if kind=='d' else None
        new_group = new['group'] if kind=='d' else None
        changed_scope = (kind=='d' and group_members(row,base['rows'])!=group_members(new,second['rows']))
        if (original==final and not changed_scope and not blockers(row,names)
                and bool(old_group)==bool(new_group)):
            result['agreements']+=1
            continue
        reason = 'reviewed_quantity' if kind=='d' else 'reviewed_processing'
        before = dict(evidence=row['fields'].get(kind),group=old_group,
                      source=obj(row['raw']).get(kind),holds=row['holds'])
        after = dict(evidence=new['fields'][kind],group=new_group,
                     source=obj(new['raw']).get(kind),review_request=second['request'])
        change(layout,base,row,kind,before,after,original,final,reason,meaning=True,
               basis=dict(review=second['request'],position=h,review_index=[second['idx'],new['idx']]))
        row['fields'][kind] = deepcopy(new['fields'][kind])
        row['holds'] = [(k,v) for k,v in row['holds'] if k not in names]
        if kind=='d':
            row.update(state='positive',group=new_group,group_key=new.get('group_key',''),absence=None,
                       member_positions=new.get('member_positions'))
        result['changes'].append(dict(position=h,field=kind,from_point=original,to_point=final))


def apply_reviews(item,layout,cards,reviews,*,pending_only=True,dose_only=True):
    logs = []
    used = set()
    for bundle in reviews:
        ticket = bundle['ticket']
        local = local_item(item,ticket)
        if (local!=bundle['item'] or ticket['item_id']!=layout.ident
                or ticket['source_hash']!=layout.text_hash):
            raise ValueError('unpaired review')
        result = dict(key=bundle['key'],ticket=ticket,agreements=0,changes=[],suggestions=[],
                      responses=deepcopy(bundle['responses']),status='unavailable')
        logs.append(result)
        bases = [c for c in cards if c['request']==ticket['request'] and c['idx']==ticket['formula']
                 and tuple(c['win'])==tuple(ticket['window'])]
        if len(bases)!=1:
            raise ValueError('wrong parent card')
        base = bases[0]
        t = base['title']['pos']
        if not t or t[1]!=ticket['title'][1] or (t,base['request']) in used:
            raise ValueError('wrong parent anchor')
        used.add((t,base['request']))
        columns = tuple(ticket['columns'])
        count = columns[3]-columns[0]
        if len(bundle['responses'])!=1:
            continue
        win,reply = bundle['responses'][0]
        if (tuple(win)!=(0,0,count,count) or reply.get('status') not in ('ok','schema_error')
                or not reply.get('usable',True) or not reply.get('document')):
            continue
        translated = dict(reply,document=rebase(reply['document'],columns[0],count))
        after = adjudicate(layout,[(columns,translated)],stage='A6')
        # A reviewer may omit the ordinal before the first title in a cropped request.
        def same_title(c):
            p = c['title']['pos']
            if not p or t[1]!=p[1]:
                return False
            if t==p:
                return True
            prefix = layout.raw[min(p[0],t[0]):max(p[0],t[0])]
            return bool(re.fullmatch(r'附方|第?[一二三四五六七八九十]{2,3}',prefix))
        matched = [c for c in after if same_title(c) and not c['holds']]
        if len(matched)!=1:
            result['status'] = 'title_unresolved'
            continue
        second = matched[0]
        amounts,preps,extra = select_updates(base,second,ticket['risks'],layout,
                                            pending_only=pending_only,dose_only=dose_only)
        result['suggestions'] = [dict(position=p,quote=layout.cite(p),kind='unconfirmed_mention',
                                  status='review',request_id=second['request'])
                                 for p in extra if inside(p,tuple(ticket['scope']))]
        base['suggestions'].extend(result['suggestions'])
        merge_fields(layout,base,second,amounts,'d',result)
        merge_fields(layout,base,second,preps,'p',result)
        result['status'] = 'updated' if result['changes'] else 'agreement' if result['agreements'] else 'no_safe_update'
    return logs
