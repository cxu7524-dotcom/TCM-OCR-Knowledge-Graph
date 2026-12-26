"""Evidence-bound changes for the third iteration; no gold labels, titles or pages."""
import re
from collections import Counter
from .layout import CITE,GroundingError,literal,ranges
from .reconcile import unique,cite,record

PART=re.compile(r'^(肉|仁|皮|根|葉|叶|末梢)(炙|煨|炒|焙|研|酒洗|炒焦|炒黃|炒黄|麩炒|蜜炙)$')
ACTION=re.compile(r'[製制洗炙炒飛飞焙煮濾滤研浸煆煅晒曬乾燥蒸拌]')
MARKER=re.compile(r'^(?:以上|已上)?(?:各|俱|均)|^等[分份]$')
SIMPLE_COND=re.compile(r'(?:若|如|或)([^加減增去換若如或者煎服水藥]{1,8})者?加$|((?:另|又|一)方)加$')

def adjust(c,card,h,key,after,why):
    old=getattr(h,key)
    if old==after:return
    setattr(h,key,after)
    record(c,why,card,{h.i:{key:old}},{h.i:{key:after}})

def run_in_segment(c,ref):
    """Allow a unique within-column crossing only if the claimed first segment actually starts the hit."""
    m=CITE.fullmatch(ref)
    if not m or not m[2] or m[3] or '|' in ref or c.level!=2:return None
    span=c.l.spans.get((m[1],m[2]))
    if not span: return None
    pick=unique(c,m[1]+':'+m[4])
    if pick and span[0]<=pick[0]<span[1]<pick[1]:return pick
    return None

def full_annotation(c,h,herb):
    """Require exact outer anchors, no new full-size text and no previous amount inside a gap."""
    if c.level!=2 or not h.p or '|' not in h.p or unique(c,h.p):return None
    pieces=[unique(c,q) for q in h.p.split('|')]
    if not all(pieces) or any(x[1]>y[0] for x,y in zip(pieces,pieces[1:])):return None
    start,end=pieces[0][0],pieces[-1][1]
    dose=unique(c,h.d)
    if not dose or dose[0]!=end or start!=herb[1] or end-start>360:return None
    if not all(kind in {'dual_right','dual_left','single_track'} for a,z,_,_,kind in c.l.slices if a<end and start<z):return None
    if not ACTION.search(c.raw[start:end]):return None
    for x,y in zip(pieces,pieces[1:]):
        gap=c.raw[x[1]:y[0]]
        from .compiler import DOSE
        if gap and (DOSE.search(gap) or re.search(r'等分|每服|各|加減|方曰',gap)):return None
    return start,end

def repair_row(c,card,h):
    if h.why:return
    for k in ('h','p','d','c'):
        v=getattr(h,k)
        if not v or v in ('-','?') or v.startswith('@') or unique(c,v): continue
        across=run_in_segment(c,v)
        if across:adjust(c,card,h,k,cite(c,across),'unique_track_crossing')
    herb=unique(c,h.h)
    if not herb:return
    a,z=herb
    prep=unique(c,h.p) if h.p else None
    if prep and prep[0]==z and c.raw[a:z].endswith(('子','果','實','实')):
        m=PART.fullmatch(c.text(prep))
        if m and c.level==2 and any(s==z and e==z+len(m[1]) and kind!='large' for s,e,_,_,kind in c.l.slices):
            z+=len(m[1])
            adjust(c,card,h,'h',cite(c,(a,z)),'part_before_action')
            adjust(c,card,h,'p',cite(c,(z,prep[1])),'part_before_action')
    if not prep and h.p:
        fixed=full_annotation(c,h,herb)
        if fixed:adjust(c,card,h,'p',cite(c,fixed),'bounded_small_type_omission')
    if h.c and h.op in ('','加'):
        # Keep an actual quoted trigger. A connector alone or an unmatched external clause is insufficient.
        clause=unique(c,h.c)
        if clause and clause[0]<a:
            target=clause
            t=c.text(clause)
            if re.match('^(一|另|又)方加',t):
                target=(clause[0],clause[0]+2)
            elif re.fullmatch(r'(若|如|或)[^加減去若如或]{1,16}加?',t):
                target=(clause[0]+1,clause[1]-int(t.endswith('加'))-int(t.removesuffix('加').endswith('者')))
            if target!=clause and target[0]<target[1]<=a and '加' in c.raw[target[1]:a]:
                adjust(c,card,h,'c',cite(c,target),'condition_core')
        elif not clause:
            parts=[unique(c,ref) for ref in h.c.split('|')]
            if len(parts)==2 and all(parts) and parts[0][1]==a-1 and c.raw[a-1]=='加' and parts[1][0]==z+1 and c.raw[z:parts[1][1]]=='等分':
                m=SIMPLE_COND.search(c.raw[parts[0][0]:a])
                if m:
                    term=m[1] or m[2];off=parts[0][0]+m.start(1 if m[1] else 2)
                    adjust(c,card,h,'c',cite(c,(off,off+len(term))),'misattached_quantity_suffix')
        fixed=unique(c,h.c)
        if (fixed and fixed[1]<=a and c.raw[fixed[1]:a] in ('加','者加') and
                h.d=='-' and c.raw.startswith('等分',z) and z+2<=c.visible[1]):
            adjust(c,card,h,'d',cite(c,(z,z+2)),'explicit_conditional_amount')

def expand_members(c,card):
    """Require a printed collective marker and a gapless neighboring sequence with no previous amount."""
    counts=Counter(h.i for h in card.rows)
    already={i for g in card.g for i in g.ids}
    for g in card.g:
        if not all(counts[i]==1 for i in g.ids) or not MARKER.match(g.m):continue
        inds=[i for i,h in enumerate(card.rows) if h.d=='@'+g.i]
        if not inds or inds!=list(range(min(inds),max(inds)+1)) or [card.rows[i].i for i in inds]!=g.ids: continue
        first=card.rows[inds[0]];where=unique(c,first.h)
        marker=unique(c,g.q)
        if not where or not marker or not c.text(marker).startswith(g.m) or first.why: continue
        extra=[]
        for prior in reversed(card.rows[:inds[0]]):
            if (prior.d!='-' or prior.i in already or prior.why or counts[prior.i]!=1 or
                (prior.op,prior.c)!=(first.op,first.c) or prior.p):break
            hp=unique(c,prior.h)
            if not hp or hp[1]!=where[0]: break
            extra.insert(0,prior);where=hp
        if extra:
            record(c,'contiguous_members_before_scope',card,g.ids,[h.i for h in extra]+g.ids)
            g.ids=[h.i for h in extra]+g.ids
            for h in extra:h.d='@'+g.i;already.add(h.i)

def split_attrs(c,card):
    """Discontinuous notes never become single assertions. Retain only wholly supported atoms."""
    from .protocol import Attribute
    attrs=[]
    for a in card.a:
        if a.k not in ('主治','功效','别名') or '|' not in a.q or unique(c,a.q) or not a.atoms:
            attrs.append(a);continue
        parts=a.q.split('|'); spans=[unique(c,q) for q in parts]
        if not all(spans) or any(x[1]>y[0] for x,y in zip(spans,spans[1:])):
            attrs.append(a);continue
        buckets=[[] for _ in parts];lost=[]
        for token in a.atoms:
            hits=[i for i,span in enumerate(spans) if token and c.text(span).count(token)==1]
            if len(hits)==1:buckets[hits[0]].append(token)
            else:lost.append(token)
        if not any(buckets):
            attrs.append(a);continue
        kept=[Attribute(k=a.k,q=q,atoms=vals) for q,vals in zip(parts,buckets) if vals]
        record(c,'separate_verbatim_passages',card,a.model_dump(),[v.model_dump() for v in kept])
        for t in lost:c.event('attribute','unassigned_atom',dict(text=t,passage=a.q),field='atoms')
        attrs.extend(kept)
    card.a=attrs

def quantity_edges(c,card):
    """Complete only a matched pair with a literal unit. Separate adjacent actions."""
    for g in card.g:
        q=unique(c,g.q)
        if not q or c.level!=2:continue
        text=c.text(q)
        needle=g.m+g.v if g.m!=g.v else g.v
        if c.stage<2 and needle and text.count(needle)==1 and text!=needle:
            left=text.index(needle);right=left+len(needle)
            if text[:left] in ('','炙','焙','煨','炒') and text[right:] in ('','製','制'):
                old=g.q
                q=(q[0]+left,q[0]+right)
                g.q=cite(c,q)
                record(c,'separate_amount_action',card,old,g.q)
        if not (g.m in ('各','俱','均') and re.fullmatch('[半一二三四五六七八九十百兩两]+',g.v)
                and c.text(q)==g.m+g.v):continue
        for x,y in zip(c.l.slices,c.l.slices[1:]):
            if (x[:2]!=q or x[2]!=y[2] or x[4]!='dual_right' or y[4]!='dual_left'
                    or y[1]>c.visible[1]):continue
            segs=c.l.blocks[x[2]]['segments']
            groups=[s[4] for s in segs if s[0] in (x[3],y[3])]
            if None in groups or len(set(groups))!=1:continue
            unit=c.text(y[:2])
            if not re.fullmatch('[錢钱兩两分斤釐厘枚個个片粒寸升合]半?',unit):continue
            before=g.model_dump()
            g.v+=unit
            g.q=cite(c,(q[0],y[1]))
            record(c,'complete_paired_unit',card,before,g.model_dump())
            break


def repair(c,cards):
    for card in cards.formulas:
        if card.kind=='mention':continue
        for h in card.rows:repair_row(c,card,h)
        quantity_edges(c,card)
        expand_members(c,card)
        split_attrs(c,card)
