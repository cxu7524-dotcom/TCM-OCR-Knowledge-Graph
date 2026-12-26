"""Verbatim blocks and a reversible evidence index. No annotations or rule imports."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter
from copy import deepcopy
import math
import re
from app.schemas import Block, source_hash_of
from extract.formula_card_extraction import EvidenceSpan
from ocr.normalize import normalize_text
from .protocol import INPUT_VERSION, fingerprint

TYPES={'large','dual_right','dual_left','single_track','unknown'}
CITE=re.compile(r'(B[1-9]\d*)(?:\.(S[1-9]\d*))?(?:#([1-9]\d{0,4}))?[:：](.+)',re.DOTALL)


class GroundingError(ValueError):
    def __init__(self, reason):
        self.reason=reason
        super().__init__(reason)


def ranges(text, q, lo=0, hi=None):
    if not q: return
    end=len(text) if hi is None else hi
    while lo<end:
        at=text.find(q,lo,end)
        if at<0: break
        yield at,at+len(q)
        lo=at+1


_LAYOUT_SPACE = " \t\r\n\u3000"
_SPACE_TABLE = str.maketrans('', '', _LAYOUT_SPACE)


def compact_literal(value):
    """Only spaces that may occur inside a typeset literal. Never strip punctuation or glyphs."""
    return value.translate(_SPACE_TABLE)


def citation_ranges(text, q, lo, hi, *, allow_space=False):
    """Enumerate exact hits first, otherwise map every compact hit back to raw codepoints."""
    if allow_space and not compact_literal(q):
        return []
    hits = list(ranges(text, q, lo, hi))
    if hits or not allow_space:
        return hits
    keep = [i for i in range(lo, hi) if text[i] not in _LAYOUT_SPACE]
    search = ''.join(text[i] for i in keep)
    return [(keep[a],keep[z-1]+1)
            for a,z in ranges(search, compact_literal(q), 0, len(search))]


def single(candidates, lo=0, hi=None):
    scoped=[r for r in candidates if lo<=r[0] and (hi is None or r[1]<=hi)]
    if not scoped: raise GroundingError('outside_scope')
    if len(scoped)>1: raise GroundingError('ambiguous')
    return scoped[0]


def literal(q):
    return ''.join(m[4] if (m:=CITE.fullmatch(s)) else s for s in q.split('|'))


class Layout:
    def __init__(self, item, *, compiler_version='1.0', legacy_grounding=False, column_attributes=False):
        if compiler_version not in ('1.0', '2.0'):
            raise ValueError('unknown compiler version')
        self.compiler_version = compiler_version
        # Reproduce immutable, already-reviewed receipts before any display upgrades.
        self.join_columns = (compiler_version == '2.0' or column_attributes) and not legacy_grounding
        self.ident=item['id']
        self.ocr=item.get('source_type')=='ocr'
        self.open_end=bool(item.get('open_end'))
        self.uncertain_regions=[]
        self.blocks=[]
        self.alias={}
        self.by_ref={}
        self.spans={}
        self.pages={}
        self.slices=[]
        self.raw=''
        self.app_blocks=[]
        previous=None
        seen=set()
        for order,b in enumerate(item['blocks']):
            ref,pid,txt=b['block_ref'],b['page_id'],b['text']
            col=b['col_id']
            page=b['page_no']
            off=len(self.raw)
            if not txt or ref in self.by_ref or not ref or not pid or type(col)!=int or type(page)!=int:
                raise ValueError('invalid column')
            if b.get('offset',off)!=off or (pid,col) in seen:
                raise ValueError('invalid offset or duplicate column')
            if previous:
                pp,pn,pc=previous
                if (pid==pp and (col<=pc or page!=pn)) or (pid!=pp and (page!=pn+1 or pid in self.pages)):
                    raise ValueError('non-contiguous half leaves or reversed columns')
            previous=pid,page,col
            seen.add((pid,col))
            page_index=self.pages.setdefault(pid,len(self.pages)+1)
            name='B'+str(order+1)
            line=b.get('line_id') or 'L'+str(col)
            segments=b.get('segments') or [dict(seg_type='unknown',text=txt)]
            cursor=0
            tracks=[]
            for j,s in enumerate(segments,1):
                kind=s.get('seg_type','unknown')
                if kind not in TYPES: raise ValueError('invalid track')
                end=cursor+len(s['text'])
                if not s['text'] or txt[cursor:end]!=s['text']: raise ValueError('bad track text')
                if list(s.get('range',[cursor,end]))!=[cursor,end]: raise ValueError('bad track range')
                sid='S'+str(j)
                group=s.get('group_id')
                if type(group)!=int: group=None
                tracks.append([sid,kind,cursor,end,group])
                self.spans[name,sid]=(off+cursor,off+end)
                self.slices.append((off+cursor,off+end,order,sid,kind))
                cursor=end
            if cursor!=len(txt): raise ValueError('track gap')
            self.alias[ref]=name
            self.by_ref[ref]=order
            self.spans[name,None]=(off,off+len(txt))
            local=dict(page_id=pid,page_no=page,block_ref=ref,line_id=line,col_id=col,reading_order=order,
                       text=txt,offset=off,bbox=b.get('bbox',[]),segments=tracks,half_order=page_index,
                       original_order=b.get('reading_order',order))
            conf=1.0
            optional={}
            if self.ocr:
                conf=b.get('conf')
                if conf is not None and (type(conf) not in (float,int) or not math.isfinite(conf) or not 0<=conf<=1):
                    raise ValueError('invalid OCR confidence')
                original=b.get('text_original') or b.get('original') or txt
                if not isinstance(original,str): raise ValueError('invalid OCR baseline')
                optional.update(text_original=original)
                local.update(source_type='ocr',conf=conf,unknown_confidence=conf is None,
                             text_original=original,ocr=deepcopy(b.get('ocr') or {}),
                             segment_provenance=deepcopy(segments))
                for track,src in zip(tracks,segments):
                    if (src.get('status',src.get('evidence_status')) in ('review','low_conf','unresolved','待核')
                            or b.get('evidence_status') in ('review','low_conf','unresolved','待核')
                            or local['ocr'].get('source_review') is True):
                        self.uncertain_regions.append((off+track[2],off+track[3]))
                if b.get('evidence_status'): local['evidence_status']=b['evidence_status']
            self.blocks.append(local)
            self.app_blocks.append(Block(page_id=pid,line_id=line,block_ref=ref,col_id=col,reading_order=order,
                                         bbox=local['bbox'],text=txt,quote=txt,conf=conf if conf is not None else 0.,
                                         source_hash=source_hash_of(pid,ref,txt),kind='paragraph',
                                         segments=segments,text_norm=normalize_text(txt),**optional))
            self.raw+=txt
        if not self.blocks: raise ValueError('empty input')
        self._slice_ends = [end for _,end,*_ in self.slices]
        self.text_hash=fingerprint(self.raw)
        self.layout_hash=fingerprint(self.blocks)

    def requires_review(self,ab):
        return bool(ab and any(a<ab[1] and ab[0]<z for a,z in self.uncertain_regions))

    def windows(self, max_chars=1200, context_chars=360):
        """Target intervals are disjoint; every target receives left and right context."""
        if max_chars<1 or context_chars<0: raise ValueError('invalid budget')
        n=len(self.blocks)
        l=0
        while l<n:
            r=l
            size=0
            while r<n and size+len(self.blocks[r]['text'])<=max_chars:
                size+=len(self.blocks[r]['text'])
                r+=1
            if l==r: raise ValueError('single block exceeds budget')
            a,b=l,r
            while a>0 and self.blocks[l]['offset']-self.blocks[a]['offset']<context_chars: a-=1
            while b<n and self.bounds((r,b))[1]-self.blocks[r]['offset']<context_chars: b+=1
            yield a,l,r,b
            l=r

    def bounds(self, indexes):
        a,b=indexes
        return (self.blocks[a]['offset'] if a<len(self.blocks) else len(self.raw),
                self.blocks[b]['offset'] if b<len(self.blocks) else len(self.raw))

    def wire(self, window=None, level=2):
        window=window or (0,0,len(self.blocks),len(self.blocks))
        a,l,r,b=window
        if level not in (0,1,2) or not 0<=a<=l<r<=b<=len(self.blocks):
            raise ValueError('invalid view')
        view={'protocol':INPUT_VERSION,'blocks':[]}
        if level==0:
            if window!=(0,0,len(self.blocks),len(self.blocks)):
                raise ValueError('flat view requires a complete short excerpt')
            view['blocks'].append({'block_ref':'B1','text':self.raw,'scope':'target'})
            return view
        for i in range(a,b):
            block=self.blocks[i]
            rec=dict(page_id='P'+str(block['half_order']),half_order=block['half_order'],
                     block_ref='B'+str(i+1),line_id='L'+str(block['col_id']),col_id=block['col_id'],
                     reading_order=block['reading_order'],text=block['text'],
                     scope='target' if l<=i<r else 'context')
            if level==2:
                rec['segments']=[dict(segment_id=sid,seg_type=k,range=[x,y],group_id=g,
                                      text=block['text'][x:y]) for sid,k,x,y,g in block['segments']]
            view['blocks'].append(rec)
        return view

    def matches(self, quote, level=2, visible=None, *, allow_space=False):
        """Resolve each citation independently. A join may span typesetting space only."""
        found=[]
        for part in quote.split('|'):
            m=CITE.fullmatch(part)
            if not m: raise GroundingError('citation_format')
            block,sid,which,q=m.groups()
            if level==0:
                if block!='B1': raise GroundingError('invalid_block')
                if sid: raise GroundingError('invalid_segment')
                lo,hi=0,len(self.raw)
            else:
                if (block,None) not in self.spans: raise GroundingError('invalid_block')
                if (block,sid) not in self.spans or (sid and level!=2): raise GroundingError('invalid_segment')
                lo,hi=self.spans[block,sid]
            if visible and not (visible[0]<=lo<hi<=visible[1]): raise GroundingError('not_visible')
            hits=citation_ranges(self.raw,q,lo,hi,allow_space=allow_space and self.compiler_version=='2.0')
            if not hits:
                raise GroundingError('quote_absent' if q not in self.raw else 'wrong_location')
            if which:
                hits=hits[int(which)-1:int(which)]
                if not hits: raise GroundingError('invalid_occurrence')
            if found:
                ends={a:z for a,z in hits}
                joined = []
                for start, end in found:
                    # Keep raw offsets, including the line ending of the first
                    # column. Never step backwards or skip a printed character.
                    if self.join_columns and allow_space:
                        while end not in ends and end < len(self.raw) and self.raw[end] in _LAYOUT_SPACE:
                            end += 1
                    if end in ends:
                        joined.append((start, ends[end]))
                hits=joined
                if not hits: raise GroundingError('discontinuous_or_reversed')
            found=hits
        return found

    def evidence(self, ab):
        if not ab: return []
        a,z=ab
        if not 0<=a<z<=len(self.raw): raise ValueError('invalid evidence range')
        result=[]
        # Segment boundaries are increasing and half open. Seek directly to
        # the first intersecting segment, including for cross-column quotes.
        for index in range(bisect_right(self._slice_ends, a), len(self.slices)):
            left,right,i,sid,kind = self.slices[index]
            if left >= z:
                break
            lo,hi=max(a,left),min(z,right)
            if lo>=hi: continue
            b=self.blocks[i]
            ev=EvidenceSpan(b['page_id'],b['block_ref'],b['line_id'],lo-b['offset'],hi-b['offset'],
                            self.raw[lo:hi],b['bbox'],self.app_blocks[i].source_hash)
            result.append(ev)
        if ''.join(e.quote for e in result)!=self.raw[a:z]: raise ValueError('evidence gap')
        return result

    def point(self,ev):
        i=self.by_ref[ev['block_ref']]
        b=self.blocks[i]
        a,z=ev.get('block_raw_range',(ev.get('start'),ev.get('end')))
        if ev['page_id']!=b['page_id'] or not 0<=a<z<=len(b['text']) or b['text'][a:z]!=ev.get('quote',ev.get('text')):
            raise ValueError('bad proof')
        return b['offset']+a,b['offset']+z

    def cite(self,ab):
        parts=[]
        for ev in self.evidence(ab):
            ref=self.alias[ev.block_ref]
            b=self.blocks[self.by_ref[ev.block_ref]]
            sid,_,a,z,_=next(s for s in b['segments'] if s[2]<=ev.start<ev.end<=s[3])
            choices=list(ranges(b['text'],ev.quote,a,z))
            nth='' if len(choices)==1 else '#'+str(choices.index((ev.start,ev.end))+1)
            parts.append(ref+'.'+sid+nth+':'+ev.quote)
        return '|'.join(parts)

    def hints(self, rules, window=None):
        """Allow only source-derived substrings/positions and controlled relationship labels."""
        a,_,_,z=window or (0,0,len(self.blocks),len(self.blocks))
        lo,hi=self.bounds((a,z))
        def proof(evidence):
            try:
                seq=[self.point(e) for e in evidence or []]
                if not seq or not lo<=seq[0][0]<seq[-1][1]<=hi: return ''
                if any(x[1]!=y[0] for x,y in zip(seq,seq[1:])): return ''
                return self.cite((seq[0][0],seq[-1][1]))
            except (ValueError,TypeError,KeyError): return ''
        def show(cell): return proof(((cell or {}).get('source') or {}).get('sources'))
        ideas=[]
        for f in rules['formulas']:
            title=show(f.get('name_field'))
            region=proof((f.get('composition') or {}).get('sources'))
            rows=[]
            for row in f['rows']:
                h=show(row['herb'])
                if not h: continue
                fields=[h,show(row['dose']),show(row.get('processing')),show(row.get('condition'))]
                while fields and not fields[-1]: fields.pop()
                rows.append(fields)
            if rows or title: ideas.append(dict(title=title,composition=region,rows=rows))
        linked=[]
        for t in rules['triples']:
            if t['relation'] not in {'组成','剂量','炮制','主治','功效'}: continue
            s,o=proof(t.get('subject_evidence')),proof(t.get('relation_evidence'))
            if s and o: linked.append([s,t['relation'],o])
        unsure=[p for u in rules.get('unresolved',[]) if (p:=show(u))]
        return dict(entries=ideas,relations=linked,uncertain=unsure,
                    row_order=['药名','剂量','炮制','条件'])
