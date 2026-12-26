"""Mechanical reference expansion. All fields retain the verbatim expression and every matching span."""
from __future__ import annotations
import re
from ..semantic_card.layout import Layout,literal,citation_ranges,GroundingError

def arr(v): return v if isinstance(v,list) else []
def string(v): return v if isinstance(v,str) else ''
def obj(v): return v if isinstance(v,dict) else {}
def block(q):
    m=re.match(r'^B([1-9]\d{0,6})(?:\.|#|:|：)',q)
    return int(m[1])-1 if m else None

def scan(layout,window,quote,value=None,level=2,*,allow_space=False,column_attribute=False):
    allow_space = (allow_space and layout.compiler_version == '2.0') or (column_attribute and layout.join_columns)
    q=string(quote)
    val=literal(q) if value is None else string(value)
    reason=''
    hits=[]
    whole=[]
    try:
        whole=layout.matches(q,level=level,visible=layout.bounds((window[0],window[3])),allow_space=allow_space)
        hits=whole if value is None else sorted({p for l,r in whole for p in citation_ranges(layout.raw,val,l,r,allow_space=allow_space)})
        if not hits: reason='value_not_in_quote'
        elif len(hits)>1: reason='ambiguous'
    except GroundingError as e: reason=e.reason
    pos=hits[0] if len(hits)==1 else None
    result = dict(q=q,value=val,pos=pos,hits=hits,whole=whole,error=reason)
    if allow_space and (any(layout.raw[a:z] != literal(q) for a,z in whole) or
                        any(layout.raw[a:z] != val for a,z in hits)):
        result['match_method'] = 'layout_whitespace'
    return result

def target(l,w,e):
    if e['pos']:
        x,y=l.bounds(w[1:3])
        return x<=e['pos'][0]<y
    index=block(e['q'])
    # Keep unlocatable predictions in the denominator unless clearly context.
    return index is None or index>=len(l.blocks) or w[1]<=index<w[2]

def active(layout, card):
    """Match projection ownership. Context headings can own target rows or attributes."""
    return (card['target'] or any(r['target'] for r in card['rows']) or
            any(target(layout, card['win'], a['text']) for a in card['attrs']))


def decode(l,responses,reading='D0',level=2):
    if reading not in ('D0','D1','D2','single'):raise ValueError('bad reading')
    cards=[]
    for win,response in responses:
        doc=obj(response.get('document'))
        rid=response.get('request_id','')
        if win is None: win=(0,0,len(l.blocks),len(l.blocks))
        for index,raw in enumerate(arr(doc.get('formulas'))):
            f=obj(raw)
            t=scan(l,win,f.get('t'),level=level)
            a=[]
            for v in arr(f.get('a')):
                z=obj(v)
                # A single attribute atom can itself straddle a column break.
                # Titles and ingredient names still require verbatim matches.
                join=l.join_columns and '|' in string(z.get('q'))
                text=scan(l,win,z.get('q'),level=level,column_attribute=join)
                atoms=arr(z.get('atoms')) or [text['value']]
                a.append(dict(kind=string(z.get('k')),text=text,
                    atoms=[scan(l,win,z.get('q'),x,level,column_attribute=join) for x in atoms],raw=v))
            groups=[obj(x) for x in arr(f.get('g'))]
            entries=[]
            for j,original in enumerate(arr(f.get('rows'))):
                x=obj(original)
                i=x.get('i')
                d=string(x.get('d'))
                ref=d[1:] if d.startswith('@') else None
                direct=[g for g in groups if ref is not None and g.get('i')==ref]
                listed=[g for g in groups if i is not None and i in arr(g.get('ids'))]
                issues=[]
                if ref is not None and not direct:issues.append('invalid_group_id')
                if len(direct)>1:issues.append('duplicate_group_id')
                if len(listed)>1:issues.append('multiple_memberships')
                if reading!='single' and (direct!=listed or ref is not None and not direct):
                    issues.append('reverse_conflict')
                if reading=='single' and (ref is not None or d and listed):
                    issues.append('mixed_dose_declarations')
                chosen=direct if reading=='D0' else listed
                if reading=='D2' and issues:chosen=[]
                g=chosen[0] if len(chosen)==1 else None
                fields={k:scan(l,win,x.get(k),level=level,allow_space=k=='p') for k in ('h','p','c') if k=='h' or x.get(k)}
                if g is not None:
                    fields['d']=scan(l,win,g.get('q'),string(g.get('v')),level,allow_space=True)
                    state='positive'
                elif ref is not None or chosen or (reading=='D2' and issues):
                    state='review'
                elif d in ('-','?','','~','!'):
                    state='missing' if d=='-' else 'review'
                else:
                    fields['d']=scan(l,win,d,level=level,allow_space=True)
                    state='positive'
                entries.append(dict(raw=original,idx=j,id=i,fields=fields,state=state,group=g,
                    issues=issues,target=target(l,win,fields['h']),listed=listed,direct=direct))
            cards.append(dict(title=t,raw=raw,win=win,request=rid,idx=index,rows=entries,attrs=a,
                              wire_schema=response.get('wire_schema'),
                              target=target(l,win,t),notes=doc.get('notes'),unresolved=doc.get('unresolved')))
    return cards

