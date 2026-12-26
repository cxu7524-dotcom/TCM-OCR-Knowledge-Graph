"""Disjoint target columns with a read-only context halo. No labels, no character rewriting."""
from __future__ import annotations

import re
from .compiler import DOSE, GROUP_MARKER, PREP

HEADING = re.compile(r'^(?:第?[一二三四五六七八九十百]{0,5}|附方|又方)?[^各錢钱分每煎服加治]{1,9}(?:散|飲|饮|湯|汤|丸|膏|丹|方|煎|餅|饼|酒|露|錠|锭)(?:治|主治|療|疗|$)')
TAIL = re.compile(r'(?:送下|調下|调下|煎服|服之|服下|為度|爲度|取效|為末|調服|等[分份]|[錢钱兩两分釐枚]半?)$')
UNSAFE = re.compile(r'(?:各|以上|俱|若|加|或|如|酒|蜜|每服|等|[一二三四五六七八九十百半])$')
CONT = re.compile(r'^(?:[錢钱兩两分釐枚]|各|等分|俱|者加|炒|炙|洗|煅|炮|去皮|若|如|或)')


class WindowPlanner:
    def __init__(self, layout, rules=None, *, context=360, max_chars=1200, max_tokens=8192):
        if context<0 or max_chars<=0 or max_tokens<128:
            raise ValueError('invalid window budget')
        if rules is not None and rules['id']!=layout.ident:
            raise ValueError('wrong rule source')
        self.l=layout
        self.blocks=layout.blocks
        self.n=len(self.blocks)
        self.max_chars=max_chars
        self.context=context
        self.soft=int(0.72*max_tokens)
        self.hints=set()
        self.herbs=set()
        self.protected=set()
        self.offsets=[b['offset'] for b in self.blocks]+[len(layout.raw)]
        def locate(cell):
            try:
                points=[layout.point(x) for x in cell['source']['sources']]
                if points and all(a[1]==b[0] for a,b in zip(points,points[1:])):
                    return points[0][0],points[-1][1]
            except (TypeError,ValueError,KeyError,IndexError):
                pass
        for f in (rules or {}).get('formulas',[]):
            t=locate(f.get('name_field'))
            if t:
                self.hints.add(t[0])
                self.protect(*t)
            for row in f.get('rows',[]):
                h=locate(row.get('herb'))
                if not h: continue
                self.herbs.add(h)
                self.protect(*h)
                for k in ('processing','dose','condition'):
                    pos=locate(row.get(k))
                    if pos:
                        self.protect(min(pos[0],h[0]),max(pos[1],h[1]))
        # 10 archived p1 windows gave 47–84 output tokens per proposed row,
        # including attributes. Use more headroom where the dictionary can undercount.
        self.cost=[0]
        for i,block in enumerate(self.blocks):
            a,z=self.offsets[i:i+2]
            text=block['text']
            hints=sum(a<=x<z for x,_ in self.herbs)
            amounts=len(DOSE.findall(text))
            scopes=len(GROUP_MARKER.findall(text))
            tracks=sum(k!='large' for _,k,*_ in block['segments'])
            dense=max(hints,amounts+scopes,tracks//2)
            self.cost.append(self.cost[-1]+len(text)+7+3*len(block['segments'])+52*dense+
                             22*scopes+28*int(self.heading(i)))
        # Protect the interior of long and paired annotations even when rule hints are absent.
        for i in range(1,self.n):
            left=self.blocks[i-1]
            right=self.blocks[i]
            if (left['segments'][-1][1]=='dual_right' and right['segments'][0][1]=='dual_left'
                    or UNSAFE.search(left['text']) or CONT.search(right['text'])):
                self.protected.add(i)

    def protect(self,a,z):
        self.protected.update(i for i,x in enumerate(self.offsets) if a<x<z)

    def heading(self,i):
        return self.offsets[i] in self.hints or HEADING.match(self.blocks[i]['text']) is not None

    def estimate(self,l,r):
        return self.cost[r]-self.cost[l]+64

    def window(self,l,r):
        a,b=l,r
        while a and self.offsets[l]-self.offsets[a]<self.context: a-=1
        while b<self.n and self.offsets[b]-self.offsets[r]<self.context: b+=1
        return a,l,r,b

    def anchored(self,l,r):
        """For a long single entry extend only the read-only left view to its heading."""
        a,l,r,b=self.window(l,r)
        if not self.context or self.heading(l) or any(self.heading(i) for i in range(a,l)):
            return a,l,r,b
        bound=min(self.max_chars,960)
        for i in range(a-1,-1,-1):
            if self.offsets[l]-self.offsets[i]>bound: break
            if self.heading(i):
                a=i
                break
        return a,l,r,b

    def safety(self,i):
        if i==self.n: return 20
        left=self.blocks[i-1]['text']
        right=self.blocks[i]['text']
        score=0
        if i in self.protected: score-=30
        if self.heading(i): score+=14
        if TAIL.search(left): score+=6
        if PREP.search(left) and self.heading(i): score+=3
        if PREP.match(right): score+=2
        if self.blocks[i]['segments'][0][1].startswith('dual_'): score-=4
        if self.heading(i-1) and len(left)<15: score-=8
        return score

    def split(self,window,minimum=18):
        _,l,r,_=window
        if r-l<2: return []
        viable=[i for i in range(l+1,r) if min(self.offsets[i]-self.offsets[l],
                     self.offsets[r]-self.offsets[i])>=minimum]
        if not viable: return []
        def quality(i):
            ratio=(self.cost[i]-self.cost[l])/(self.cost[r]-self.cost[l])
            return self.safety(i)-20*abs(0.5-ratio)
        cut=max(viable,key=quality)
        return [self.window(l,cut),self.window(cut,r)]

    def plan(self,mode='W3'):
        if mode not in {'W0','W1','W2','W3'}: raise ValueError('unknown window policy')
        l=0
        while l<self.n:
            r=l+1
            if mode=='W2':
                while r<self.n and self.blocks[r]['page_id']==self.blocks[l]['page_id']: r+=1
            else:
                cap=min(320,self.max_chars) if mode=='W1' else self.max_chars
                while r<self.n and self.offsets[r+1]-self.offsets[l]<=cap:
                    if mode=='W3' and self.estimate(l,r+1)>self.soft: break
                    r+=1
                if mode=='W3' and r<self.n and r-l>1:
                    # A natural end before the cap is preferred to breaking a group.
                    size=self.cost[r]-self.cost[l]
                    choices=[i for i in range(l+1,r+1) if self.cost[i]-self.cost[l]>=0.35*size]
                    r=max(choices,key=lambda i:self.safety(i)+7*(self.cost[i]-self.cost[l])/size)
            yield self.anchored(l,r) if mode=='W3' else self.window(l,r)
            l=r
