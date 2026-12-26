"""Narrow re-interpretations of model evidence. All edits are recorded and revalidated."""
from collections import Counter,defaultdict
from .layout import single,GroundingError
from .protocol import Shared

_NUM='〇一二三四五六七八九'
def _number(n):
    hi,lo=divmod(n,10)
    return ('' if hi==1 else _NUM[hi])+'十'+(_NUM[lo] if lo else '')

ORDINALS={_number(i):i for i in range(10,100)}

def unique(c,q):
    try:return single(c.l.matches(q,c.level,c.visible))
    except GroundingError:return None

def cite(c,ab):
    if c.level==2:return c.l.cite(ab)
    out=[]
    if c.level==0:
        spans=[('B1',0,len(c.raw))]
    else:
        spans=[('B'+str(i+1),b['offset'],b['offset']+len(b['text'])) for i,b in enumerate(c.l.blocks)]
    from .layout import ranges
    for name,a,z in spans:
        lo,hi=max(a,ab[0]),min(z,ab[1])
        if lo>=hi: continue
        q=c.raw[lo:hi]
        opts=list(ranges(c.raw,q,a,z))
        which='' if len(opts)==1 else '#'+str(opts.index((lo,hi))+1)
        out.append(name+which+':'+q)
    return '|'.join(out)

def record(c,what,card,old,new):
    c.amendments.append(dict(window=c._window_id,change=what,formula=card.id,before=old,after=new))

def headings(c,formulas):
    # Remove only independently corroborated sequential ordinals. Never split a lone numeric name.
    observed=[]; prefs=[]
    for card in formulas:
        if card.kind!='entry':continue
        ab=unique(c,card.t)
        if not ab:continue
        a,z=ab
        if c.level==0:
            start=a
        else:
            start=next(b['offset'] for b in c.l.blocks if b['offset']<=a<b['offset']+len(b['text']))
        if a-start>4:continue
        prefix=c.raw[start:a]
        if prefix and prefix not in ORDINALS:continue
        if not prefix and c.raw.startswith('附方',a) and z-a>=4:
            new=cite(c,(a+2,z))
            record(c,'introductory_marker',card,card.t,new)
            card.t=new
            continue
        opts={v:len(k) for k,v in ORDINALS.items() if z-start-len(k)>=2 and c.raw.startswith(k,start)
              and (not prefix or k==prefix)}
        observed.append((start,a,z,card));prefs.append(opts)
    for i,((off,a,z,card),opts) in enumerate(zip(observed,prefs)):
        if off!=a:continue
        supported=[]
        for n,k in opts.items():
            prev=i>0 and observed[i-1][0]<off and n-1 in prefs[i-1]
            after=i+1<len(observed) and observed[i+1][0]>off and n+1 in prefs[i+1]
            if prev or after:supported.append((int(prev)+int(after),k))
        if not supported: continue
        best=max(p[0] for p in supported)
        cuts={p[1] for p in supported if p[0]==best}
        if len(cuts)!=1:continue
        cut=next(iter(cuts))
        new=cite(c,(off+cut,z))
        record(c,'number_sequence',card,card.t,new)
        card.t=new

def consolidate(c,card):
    """Several direct links to *one* printed occurrence, explicit scope, contiguous original herbs."""
    occupied={x for group in card.g for x in group.ids}
    occurrences=defaultdict(list)
    for i,h in enumerate(card.rows):
        if h.i in occupied or h.d in ('-','?') or h.d.startswith('@') or h.why: continue
        dose=unique(c,h.d)
        if dose: occurrences[dose].append(i)
    ids={g.i for g in card.g}
    for (a,z),ix in occurrences.items():
        if len(ix)<2 or ix!=list(range(ix[0],ix[-1]+1)):continue
        rows=[card.rows[i] for i in ix]
        if len({(r.op,r.c) for r in rows})>1:continue
        positions=[unique(c,r.h) for r in rows]
        if not all(positions) or any(x[1]!=y[0] for x,y in zip(positions,positions[1:])):continue
        text=c.raw[a:z]
        if text.startswith(('各','俱')): start=a; marker=text[0]; value=text[1:]
        elif text in ('等分','等份'):start=a;marker=value=text
        elif a>c.visible[0] and c.raw[a-1] in '各俱':start=a-1;marker=c.raw[start];value=text
        else:continue
        if not value or positions[-1][1]!=start:continue
        i='auto'+str(ix[0]+1)
        if i in ids:continue
        g=Shared(i=i,q=cite(c,(start,z)),m=marker,v=value,ids=[r.i for r in rows])
        record(c,'same_scoped_occurrence',card,[r.d for r in rows],g.model_dump())
        for r in rows:r.d='@'+i
        card.g.append(g);ids.add(i)

def reconcile(c,cards):
    headings(c,cards.formulas)
    for card in cards.formulas:
        consolidate(c,card)
