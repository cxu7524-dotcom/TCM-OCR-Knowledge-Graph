"""Native-pixel, OCR-independent vertical glyph count hypotheses."""
from dataclasses import dataclass
import math

import cv2
import numpy as np


@dataclass(frozen=True)
class Ink:
    mask: np.ndarray
    components: tuple
    threshold: float
    contrast: float
    ruling_removed: int


def _ink(gray, adaptive):
    h,w=gray.shape
    threshold, raw=cv2.threshold(gray,0,1,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    if adaptive and min(h,w)>=15:
        size=max(15,min(81,(w//2)|1))
        local=cv2.adaptiveThreshold(gray,1,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV,size,9)
        k=max(5,2*round(.19*w)+1)
        local_paper=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        row=np.arange(h)[:,None]
        edge_zone=(row<.34*h)|(row>=.66*h)
        weak_at_edge=edge_zone & (local_paper.astype(np.int16)-gray>=19)
        raw=((raw>0)|((local>0)&((gray<min(235,threshold+28))|weak_at_edge))).astype(np.uint8)
    raw[:,raw.mean(axis=0)>.75]=0
    _, labels, stats, centers=cv2.connectedComponentsWithStats(raw,8)
    keep=np.ones(len(stats),dtype=np.uint8)
    keep[0]=0
    rules=0
    components=[]
    for i,((x,y,ww,hh,area),(cx,cy)) in enumerate(zip(stats,centers)):
        if not i: continue
        edge=x<=.11*w or x+ww>=.89*w
        ruling=edge and ww<=max(3,.16*w) and hh>=max(.23*w,2.6*ww)
        if ruling: rules+=1
        if ruling or area<max(3,.0013*w*w):
            keep[i]=0
        else:
            components.append((int(x),int(y),int(ww),int(hh),int(area),float(cx),float(cy)))
    return Ink(keep[labels],tuple(components),threshold,
               float(np.percentile(gray,96)-np.percentile(gray,6)),rules)


def _runs(flags):
    idx=np.flatnonzero(flags)
    return [(int(a[0]),int(a[-1]+1)) for a in np.split(idx,np.where(np.diff(idx)>1)[0]+1) if len(a)]


def _hypothesis(ink, pitch):
    m=ink.mask
    h,w=m.shape
    rows=m.sum(axis=1)
    # Projection positions are tested against connected ink; tiny rows alone
    # are not independent characters.
    raw=_runs(rows>=max(2,round(w*.055)))
    substantial=[(a,b) for a,b in raw if (b-a>=max(2,.022*pitch) or
                    (b-a==1 and rows[a]>=.53*w and pitch<47))
                    and rows[a:b].sum()>=.021*pitch*pitch]
    if not substantial:
        return [],[],["no_substantial_ink"],0,{"projection_raw":raw,"merges":[],"splits":[]}
    # Isolated clipping at the boundary is commonly an adjacent character or rule.
    # Keep it visible as unassigned evidence, not a counted character.
    clipped=[]
    if len(substantial)>1:
        for side in (0,-1):
            if len(substantial)<=1: break
            a,b=substantial[side]
            edge=(a<=.035*pitch) if side==0 else (h-b<=.035*pitch)
            if edge and b-a<.40*pitch:
                clipped.append((a,b))
                substantial.pop(side)
    def extent(a,b):
        yy,xx=np.nonzero(m[a:b])
        if not len(xx):return (0,0)
        return (int(np.quantile(xx,.04)),int(np.quantile(xx,.96))+1)
    def bars(a,b):
        # Broad thin separated horizontal ridges, not arbitrary character fragments.
        local=_runs(rows[a:b]>=max(2,round(w*.055)))
        pieces=[]
        for u,v in local:
            if v-u>.19*pitch:return []
            x,X=extent(a+u,a+v)
            if X-x<.39*pitch:return []
            pieces.append((x,X))
        return pieces
    groups=[list(substantial[0])]
    merges=[]
    for a,b in substantial[1:]:
        A,B=groups[-1]
        gap=a-B
        span=b-A
        # Merge nearby pieces only if the combined span resembles one glyph,
        # and don't combine two already normally sized characters.
        inside=gap<=.24*pitch and span<=1.42*pitch and min(B-A,b-a)<.43*pitch
        compact_halves=(gap<=.13*pitch and span<=1.06*pitch
                        and max(B-A,b-a)<=.67*pitch)
        shafts,more=bars(A,B),bars(a,b)
        parallel=(bool(shafts and more) and len(shafts)+len(more)<=3
                  and span<=1.12*pitch and gap<=.73*pitch
                  and min(X for x,X in shafts+more)-max(x for x,X in shafts+more)>=.32*pitch)
        xb,Xb=extent(A,B); xr,Xr=extent(a,b)
        thin_independent=((B-A)<=.18*pitch and Xb-xb>=.58*pitch or
                          (b-a)<=.18*pitch and Xr-xr>=.58*pitch) and max(B-A,b-a)>.62*pitch and gap>=.19*pitch
        same_component=any(cy<a and y+h>=a+.13*pitch and y<=B-.13*pitch
                           and area>.11*pitch*pitch for x,y,w,h,area,cx,cy in ink.components)
        if parallel or same_component or ((inside or compact_halves) and not thin_independent):
            merges.append((A,B,a,b,"parallel_strokes" if parallel else "same_component" if same_component else "nearby_parts"))
            groups[-1][1]=b
        else:
            groups.append([a,b])
    # Split elongated components at measured valleys, never equal-width slices.
    split=[]
    unresolved=[]
    splits=[]
    smooth=np.convolve(rows,np.ones(max(3,round(.06*pitch)))/max(3,round(.06*pitch)),mode="same")
    for a,b in groups:
        pending=[(a,b)]
        while pending:
            A,B=pending.pop()
            if B-A<1.39*pitch:
                split.append((A,B))
                continue
            margin=max(3,round(.50*pitch))
            candidates=[]
            choices=[q for q in range(A+margin,B-margin+1) if q<B and q<len(rows)]
            # Evaluate a few well-separated minima, not every pixel on long columns.
            minima=[]
            for q in sorted(choices,key=lambda q:float(smooth[q])+.12*w*abs(q-(A+B)/2)/(B-A)):
                if all(abs(q-i)>=max(2,.10*pitch) for i in minima):
                    minima.append(q)
                    if len(minima)==6:break
            for q in minima:
                if q>=B or q>=len(rows):continue
                yl,yh=smooth[A:q],smooth[q:B]
                peak=min(float(np.percentile(yl,75)),float(np.percentile(yh,75)))
                if peak<max(2,.15*w):continue
                density=float(smooth[q])/peak
                x1,X1=extent(A,q); x2,X2=extent(q,B)
                if min(X1-x1,X2-x2)<.41*pitch:continue
                cross=sum(area for x,y,ww,hh,area,cx,cy in ink.components
                          if y+.18*pitch<q<y+hh-.18*pitch and area>.09*pitch*pitch)
                mass=max(1,min(int(rows[A:q].sum()),int(rows[q:B].sum())))
                # Prefer a valley that does not cut through the body of a substantial component.
                if density<=.64 and (cross/mass<=.66 or density<=.32):
                    quality=density+.27*min(1,cross/mass)+.14*abs((q-A)-(B-q))/(B-A)
                    candidates.append((quality,q,density,cross/mass))
            if candidates:
                _,q,depth,bridge=min(candidates)
                pending.extend([(q,B),(A,q)])
                clear=depth<=.50 and bridge<=.30 and min(q-A,B-q)>=.49*pitch
                splits.append((A,q,B,round(depth,4),round(bridge,4),clear))
                unresolved.append("supported_ink_valley" if clear else "projection_split_in_joined_ink")
            else:
                split.append((A,B))
                if B-A>1.62*pitch:
                    unresolved.append("unsplit_joined_ink")
    split.sort()
    bands=[]
    for a,b in split:
        yy,xx=np.nonzero(m[a:b])
        if not len(xx): continue
        x,X=np.quantile(xx,[.015,.985])
        thickness=b-a
        width=X-x+1
        if width<.16*pitch and thickness<.58*pitch:
            unresolved.append("small_ink_component")
            continue
        if thickness<.23*pitch and width<.51*pitch:
            unresolved.append("small_ink_component")
            continue
        bands.append((int(x),a,min(w,int(math.ceil(X))+1),b))
    if clipped:
        unresolved.append("edge_clipped_ink")
    return bands,clipped,sorted(set(unresolved)),len(substantial),{"projection_raw":raw,"merges":merges,"splits":splits}


def estimate_glyph_count(crop, *, pitch_hint=None, small=False):
    h,w=crop.shape[:2]
    if min(h,w)<10:
        return None
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    if int(gray.max())-int(gray.min())<18:
        return None
    masks=[_ink(gray,False),_ink(gray,True)]
    # Local paper shading or a scan patch can appear as a large solid ink slab.
    # Flatten only when both dense consecutive rows and changing paper tone support it.
    slab=max((b-a for a,b in _runs(masks[0].mask.mean(axis=1)>.62)),default=0)
    paper=np.quantile(gray,.85,axis=1)
    background_corrected=slab>=max(4,.23*w) and float(np.percentile(paper,90)-np.percentile(paper,10))>=24
    if background_corrected:
        k=max(5,2*round(.275*w)+1)
        closed=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
        local=(255-np.clip(2.2*(closed.astype("float32")-gray),0,255)).astype("uint8")
        cleaned=[_ink(local,False),_ink(local,True)]
        if cleaned[0].mask.mean()>=.045 and cleaned[0].mask.mean()<.90*masks[0].mask.mean():
            masks=cleaned
        else:
            background_corrected=False
    if all(not s.components or s.mask.mean()>.58 for s in masks):
        return None
    # Physical bounds from track width and robust measured ink widths.
    core=masks[0].mask
    yy,xx=np.nonzero(core)
    if len(xx)<max(9,.025*w*w):
        return None
    horizontal_extent=float(np.quantile(xx,.95)-np.quantile(xx,.05)+1)
    pitch=max(.65*w, min(1.38*w,(1.09 if small else .86)*w+.16*(horizontal_extent-.72*w)))
    if pitch_hint and .66*w<=pitch_hint<=1.45*w:
        pitch=.62*pitch+.38*pitch_hint
    runs=[_hypothesis(m,pitch*f) for m,f in ((masks[0],1),(masks[1],1),
                                              (masks[0],.90),(masks[0],1.13))]
    # Choose maximum support across threshold/physical-size perturbations;
    # Otsu at the native estimate breaks ties.
    nums=[len(r[0]) for r in runs]
    j=max(range(len(nums)), key=lambda i:(nums.count(nums[i]),-i))
    def terminal_evidence(a,b):
        # A different threshold may reveal a faint intact isolated edge band.
        if len(b)!=len(a)+1 or not a:return False
        for i in (0,-1):
            x,y,X,Y=b[i]
            if X-x<.48*pitch or not max(1,.035*pitch)<=Y-y<=.85*pitch:continue
            is_before= i==0 and y>=.06*pitch and a[0][1]-Y>=.36*pitch
            is_after= i==-1 and h-Y>=.06*pitch and y-a[-1][3]>=.36*pitch
            rest=b[1:] if i==0 else b[:-1]
            if (is_before or is_after) and all(max(0,min(q[3],v[3])-max(q[1],v[1])) >= .52*min(q[3]-q[1],v[3]-v[1])
                                                for q,v in zip(a,rest)):
                return True
        return False
    terminal_recovered=terminal_evidence(runs[j][0],runs[1][0])
    if terminal_recovered:j=1
    boxes,clipped,reasons,proj,geometry=runs[j]
    if not boxes:
        return None
    lo,hi=min(nums),max(nums)
    if "unsplit_joined_ink" in reasons:
        hi=max(hi,len(boxes)+sum(b-a>1.62*pitch for _,a,_,b in boxes))
    if "projection_split_in_joined_ink" in reasons:
        lo=max(1,min(lo,len(boxes)-1))
    if "small_ink_component" in reasons:
        hi=max(hi,len(boxes)+1)
    if "edge_clipped_ink" in reasons:
        # A clipped stroke has uncertain identity, not positive evidence of loss.
        hi=max(hi,len(boxes)+len(clipped))
    if hi!=lo:
        reasons=sorted(set(reasons)|{"count_hypotheses_disagree"})
    count=len(boxes)
    heights=[b-a for _,a,_,b in boxes if b-a>.34*pitch]
    if len(heights)>2 and max(heights)>1.85*min(heights) and max(heights)>1.24*pitch:
        reasons=sorted(set(reasons)|{"mixed_size_or_joined_ink"})
        # An image-supported split of a shaded slab is already checked on
        # both sides; mismatched heights alone do not veto a stable count.
        stable_clear=background_corrected and nums.count(count)>=3 and any(s[-1] for s in geometry["splits"])
        if not stable_clear:
            lo=max(1,min(lo,count-1))
            hi=max(hi,count+1)
    return dict(boxes=boxes,clipped=clipped,expected_count_min=lo,expected_count_max=hi,
                estimated_count=count,count_confidence=round(.83*nums.count(count)/len(nums)/(1+.25*(hi-lo)),4),
                uncertainty_reasons=reasons,evidence={"projection_run_count":proj,
                    "component_count":len(masks[0].components),"candidate_counts":nums,
                    "local_glyph_height_px":round(pitch,2),
                    "effective_ink_width_px":round(horizontal_extent,2),
                    "global_otsu_threshold":round(masks[0].threshold,2),
                    "gray_contrast":round(masks[0].contrast,2),
                    "rulings_removed":masks[0].ruling_removed,
                    "ctc_count":None,"background_corrected":background_corrected,
                    "terminal_recovered":terminal_recovered,"geometry":geometry})
