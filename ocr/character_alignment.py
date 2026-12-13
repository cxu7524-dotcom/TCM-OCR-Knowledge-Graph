"""Monotone alignment of OCR code points to image evidence; never edits OCR."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import math
import time
import unicodedata

import cv2
import numpy as np

from .character_regions import text_chars


@dataclass(frozen=True)
class CropTransform:
    """Affine geometry for page crop -> resized/padded -> quarter turn.

    Coordinates are pixel edges. 'ccw' maps original top to model left.
    """
    page_bbox: tuple
    scaled_width: int
    scaled_height: int
    padding: tuple  # left, top, right, bottom in working pixels
    rotation: str = "ccw"

    def y_for_model_fraction(self, f):
        if self.rotation not in {"ccw","cw"}:
            return None
        _,y,_,Y=self.page_bbox
        _,t,_,b=self.padding
        sw=self.scaled_height+t+b
        position=(f if self.rotation=="ccw" else 1-f)*sw
        relative=(position-t)/self.scaled_height
        if not 0<=relative<=1:
            return None
        return y+relative*(Y-y)

    def ctc_band(self, signal, rel_peak):
        center=self.y_for_model_fraction(rel_peak)
        if center is None:
            return None
        x,y,X,Y=self.page_bbox
        lr=[self.y_for_model_fraction(f) for f in (signal.rel_pos,signal.rel_end)]
        ends=[v for v in lr if v is not None]
        return [x,max(y,math.floor(min([center-.5,*ends]))),
                X,min(Y,math.ceil(max([center+.5,*ends])))],center


def prepare_ctc_crop(crop, page_bbox, *, small=False):
    if crop.ndim==2:
        crop=cv2.cvtColor(crop,cv2.COLOR_GRAY2BGR)
    h,w=crop.shape[:2]
    # Keep height/width geometry explicit; do not invoke desktop or remote OCR.
    scale=2 if small and w<100 else 1
    if scale!=1:
        crop=cv2.resize(crop,(w*scale,h*scale),interpolation=cv2.INTER_CUBIC)
    pad=max(4,round(w*scale*.09))
    edges=np.concatenate((crop[0],crop[-1],crop[:,0],crop[:,-1]),axis=0)
    value=np.median(edges,axis=0)
    value=float(value) if crop.ndim==2 else tuple(float(x) for x in value)
    prepared=cv2.copyMakeBorder(crop,pad,pad,pad,pad,cv2.BORDER_CONSTANT,value=value)
    return (np.ascontiguousarray(np.rot90(prepared)),
            CropTransform(tuple(page_bbox),w*scale,h*scale,(pad,)*4))


def _key(char):
    return unicodedata.normalize("NFKC",char)


def _monotone(rows, cols, edges, tolerance):
    """Complete DAG shortest path with all locally credible alternatives."""
    @lru_cache(None)
    def outgoing(i,j):
        return tuple(edges(i,j))
    f={(0,0):0.}
    for i in range(rows+1):
        for j in range(cols+1):
            if (i,j) not in f: continue
            for I,J,cost,tag in outgoing(i,j):
                f[I,J]=min(f.get((I,J),math.inf),f[i,j]+cost)
    back={(rows,cols):0.}
    for i in range(rows,-1,-1):
        for j in range(cols,-1,-1):
            cand=[cost+back[I,J] for I,J,cost,tag in outgoing(i,j) if (I,J) in back]
            if cand: back[i,j]=min(cand)
    best=f[rows,cols]
    return [(i,j,I,J,tag) for (i,j),prefix in f.items()
            for I,J,cost,tag in outgoing(i,j)
            if prefix+cost+back.get((I,J),math.inf)<=best+tolerance+1.e-9]


def _anchors(chars, signals):
    n,m=len(chars),len(signals)
    def edges(i,j):
        if i<n: yield i+1,j,1.,"extra_ocr"
        if j<m: yield i,j+1,1.,"other_ctc"
        if i<n and j<m and _key(chars[i][1])==_key(signals[j]["char"]):
            yield i+1,j+1,.08*(1-signals[j]["ocr_confidence"]),"same"
    options=[set() for _ in chars]
    for i,j,I,J,tag in _monotone(n,m,edges,.13):
        if I>i:
            options[i].add(j if tag=="same" else None)
    return {i:next(iter(s)) for i,s in enumerate(options) if len(s)==1 and None not in s}


def _joined_ink_split(region, box):
    """Only doubt a band bordering a recorded split, not every band in its region."""
    evidence=region.get("count_evidence", [])
    windows=region.get("windows") or [region["bbox"][1:4:2]]
    for k,item in enumerate(evidence):
        page_ys=item.get("crop_page_y")
        if page_ys is None:
            if len(windows)!=len(evidence):
                continue  # Older evidence can omit unsuccessful windows.
            page_ys=windows[k]
        offset=page_ys[0]
        for a, cut, b, _density, _bridge, clear in item.get("geometry", {}).get("splits", ()):
            if offset+a<=box[1]<box[3]<=offset+b and offset+cut in (box[1], box[3]):
                return {"page_y":offset+cut, "basis":"supported_ink_valley" if clear
                        else "projection_split_in_joined_ink"}
    return None


def _weak_split_after_short_band(region, bands, pitch):
    """A strong bridge plus nearby anomalous upstream ink can mask a shift."""
    if len(region.get("windows", ())) < 2:
        return set()
    risky=set()
    for item in region.get("count_evidence", ()):
        page_ys=item.get("crop_page_y")
        if not page_ys:
            continue
        offset=page_ys[0]
        for start,cut,end,_density,bridge,clear in item.get("geometry", {}).get("splits", ()):
            if clear or bridge < 2:
                continue
            start,cut,end=(offset+v for v in (start,cut,end))
            short_upstream=any(0 <= start-q[3] <= 4.5*pitch and
                               q[3]-q[1] < .3*pitch for q in bands)
            if short_upstream:
                risky.update(j for j,q in enumerate(bands)
                             if start<=q[1]<q[3]<=end and cut in (q[1],q[3]))
    return risky


def _mixed_unsplit_bands(region, bands, pitch, n):
    """Find a short local displacement risk, without changing the bands."""
    if n != len(bands) or n > 8:
        return set()
    risky=set()
    for u in region.get("local_ink_uncertainties", ()):
        if u.get("reason") != "joined_ink_local_count_uncertain":
            continue
        box=u["bbox"]
        for j,q in enumerate(bands):
            if not (q[1]<box[3] and box[1]<q[3]) or q[3]-q[1]<=1.34*pitch:
                continue
            if j and 0<=q[1]-bands[j-1][3]<=2*pitch:
                previous=bands[j-1]
                if previous[3]-previous[1]<.8*(q[3]-q[1]):
                    risky.update((j-1,j))
    return risky


def align_region(region, signals=()):
    """Return conservative statuses and candidate boxes in page coordinates."""
    chars=text_chars(region["text"])
    bands=region.get("bands",[])
    n,m=len(chars),len(bands)
    if not bands:
        return [{"status":"unavailable","char":c,"text_index":ix,"bbox":None,
                 "alignment_source":"none","ocr_confidence":None,
                 "reason":"no_glyph_candidates"} for ix,c in chars]
    if region.get("source")=="uncovered_parent":
        return [{"status":"ambiguous","char":None,"text_index":None,"bbox":q,
                 "alignment_source":"ink_only","ocr_confidence":None,
                 "reason":"unassigned_ink_no_grounded_ocr_text"} for q in bands]
    priors=[r["local_glyph_height_px"] for r in region.get("count_evidence",[])
            if r.get("local_glyph_height_px")]
    pitch=float(np.median(priors)) if priors else max(1,region["bbox"][2]-region["bbox"][0])
    mixed_risk=_mixed_unsplit_bands(region,bands,pitch,n)
    weak_split_risk=_weak_split_after_short_band(region,bands,pitch)
    anchors=_anchors(chars,signals) if signals and (n+1)*(len(signals)+1)<35000 else {}
    partial=region.get("expected_count_min") is None
    def match_cost(i,box):
        y=(box[1]+box[3])/2
        if i in anchors:
            source=signals[anchors[i]]
            cy=source["page_y"]
            if source.get("source")=="raw_ctc_window_replay" and not box[1]<=cy<box[3]:
                return 2.8+min(2.,abs(cy-y)/pitch)
            if box[1]-.17*pitch<=cy<=box[3]+.17*pitch:
                return .10+.28*min(1.,abs(cy-y)/pitch)
            return 2.8+min(2.,abs(cy-y)/pitch)
        return .36
    def edges(i,j):
        if i<n: yield i+1,j,1.0,"extra_ocr_candidate"
        if j<m: yield i,j+1,1.0,"missing_candidate"
        if i<n and j<m:
            box=bands[j]
            hh=box[3]-box[1]
            yield i+1,j+1,match_cost(i,box),"matched"
            if j+1<m:
                q=bands[j+1]
                span=q[3]-box[1]
                if 0<=q[1]-box[3]<.22*pitch and span<1.38*pitch and min(hh,q[3]-q[1])<.52*pitch:
                    box2=[min(box[0],q[0]),box[1],max(box[2],q[2]),q[3]]
                    yield i+1,j+2,.69+match_cost(i,box2),"split_candidate"
            if i+1<n and hh>1.34*pitch and n>m:
                yield i+2,j+1,.56+.5*(match_cost(i,box)+match_cost(i+1,box)),"merged_candidate"
    if (n+1)*(m+1)>35000:
        return [{"status":"unavailable","char":c,"text_index":ix,"bbox":None,
                 "alignment_source":"none","ocr_confidence":None,
                 "reason":"alignment_state_budget"} for ix,c in chars]
    char_choices=[set() for _ in chars]
    ink_choices=[set() for _ in bands]
    for i,j,I,J,tag in _monotone(n,m,edges,.25):
        for k in range(i,I):
            char_choices[k].add((j,J,tag))
        for k in range(j,J):
            ink_choices[k].add((i,I,tag))
    result=[]
    for i,(ix,c) in enumerate(chars):
        opts=char_choices[i]
        data=dict(char=c,text_index=ix,bbox=None,alignment_source="none",ocr_confidence=None,
                  alignment_score=None,coordinate_basis="page_pixels",source_region=region["region_id"])
        if len(opts)!=1:
            result.append({**data,"status":"ambiguous","reason":"multiple_monotone_paths",
                           "candidate_boxes":sorted({tuple(bands[k]) for j,J,_ in opts for k in range(j,J)})})
            continue
        j,J,tag=next(iter(opts))
        if j==J:
            result.append({**data,"status":tag,"reason":"no_unique_ink_support"})
            continue
        q=[min(b[0] for b in bands[j:J]),bands[j][1],max(b[2] for b in bands[j:J]),bands[J-1][3]]
        signal=signals[anchors[i]] if i in anchors else None
        usable=signal is not None and match_cost(i,q)<1
        src="ctc_and_ink" if usable else "ink_only"
        conflict=[s for s in signals if q[1]<=s["page_y"]<q[3] and _key(s["char"])!=_key(c)]
        blocked=any(q[1]<u["bbox"][3] and u["bbox"][1]<q[3]
                    for u in region.get("partial_ranges", ())) if partial else False
        local=(partial and not blocked and tag=="matched" and usable and
               signal.get("source")=="raw_ctc_window_replay" and
               signal["ocr_confidence"]>=.70 and not conflict and
               q[1]<=signal["page_y"]<q[3])
        mixed_uncertain=(tag=="matched" and j in mixed_risk and
                         not (usable and signal["ocr_confidence"]>=.70))
        split_uncertain=(tag=="matched" and j in weak_split_risk and
                         not (usable and signal["ocr_confidence"]>=.70 and
                              q[1]<=signal["page_y"]<q[3] and not conflict))
        uncertain=(partial and not local) or (signal is not None and not usable) or mixed_uncertain or split_uncertain
        split=_joined_ink_split(region,q) if not usable or split_uncertain else None
        doubt=("conflicting_ctc_character" if conflict and not usable else
               "low_ctc_probability" if usable and signal["ocr_confidence"]<.70 else
               "joined_ink_glyph_unverified" if split else None)
        glyph_status=("conflicting_spatial_signal" if doubt=="conflicting_ctc_character" else
                      "low_probability" if doubt=="low_ctc_probability" else
                      "reliable_spatial_anchor" if usable else
                      ("no_matching_spatial_anchor" if signals else
                       region.get("ctc_reason") or "ctc_not_requested"))
        result.append({**data,"status":"ambiguous" if uncertain else tag,
                       "bbox":q,"alignment_source":src,
                       "ocr_confidence":signal["ocr_confidence"] if usable else None,
                       "alignment_score":.88 if usable and not uncertain else .59 if not uncertain else .28,
                       "reason":("mixed_size_adjacent_unsplit_ink" if mixed_uncertain else
                                 "weak_split_after_short_ink" if split_uncertain else
                                 "partial_or_ctc_conflict" if uncertain else None),
                       **({"alignment_scope":"local_only"} if local else {}),
                       "character_doubt":doubt,
                       "glyph_evidence_status":glyph_status,
                       **({"joined_ink_split":split} if split else {}),
                       "ctc_alternatives":[{"char":s["char"],"ocr_confidence":s["ocr_confidence"]} for s in conflict]})
    for j,q in enumerate(bands):
        opts=ink_choices[j]
        missed=any(tag=="missing_candidate" for _,_,tag in opts)
        if not missed: continue
        certain=len(opts)==1 and not partial and region["status"]=="missing_risk"
        result.append({"status":"missing_candidate" if certain else "ambiguous",
                       "char":None,"text_index":None,"bbox":q,"coordinate_basis":"page_pixels",
                       "alignment_source":"ink_only","ocr_confidence":None,
                       "source_region":region["region_id"],
                       "reason":"unexplained_ink" if certain else "unresolved_position"})
    return result


def _long_ctc_window(image, region, window):
    """Fit a real crop, retaining its disjoint owner. Never stretch a narrow column."""
    x,y,X,Y=region["bbox"]
    a,b,c,d=window
    w=X-x
    if not y<=a<=c<d<=b<=Y:
        return None,"ctc_geometry_unsuitable"
    nearby=[q for q in region["bands"] if a<q[3] and q[1]<b]
    if not any(c<q[3] and q[1]<d for q in nearby):
        return None,"ctc_no_ink"
    # Large guard margins are not useful content width. Reject what looks
    # like a skinny stroke in empty paper, particularly around a hard seam.
    widths=[q[2]-q[0] for q in nearby]
    effective=float(np.median(widths))
    if w<12 or effective<max(8,.37*w):
        return None,"ctc_geometry_unsuitable"
    limit=8*w
    if b-a>limit:
        # Trim only verified paper outside the owner's core. Hard ink
        # crossing the edge must not be cropped out and called a full window.
        if d-c>limit:
            return None,"ctc_geometry_unsuitable"
        crop=image[a:b,x:X]
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
        _, ink=cv2.threshold(gray,0,1,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
        row=ink.sum(axis=1)
        blank=lambda k: (a<=k<b and
                         all(not q[1]<=k<q[3] for q in nearby) and
                         np.max(row[max(0,k-a-1):k-a+2])<=max(1,.025*w))
        starts=[k for k in range(max(a,d-limit),c+1) if blank(k)] + [a]
        ends=[k for k in range(max(d,a+1),b) if blank(k)] + [b]
        fits=[(A,B) for A in starts for B in ends if B-A<=limit]
        if not fits:
            return None,"ctc_geometry_unsuitable"
        a,b=max(fits,key=lambda p:(p[1]-p[0],-abs((c-p[0])-(p[1]-d))))
    return ([x,a,X,b],(c,d),effective),None


def _owned_window_signals(raw, transform, owner, region, window_index=None):
    signals=[]
    for ch in (raw.chars if raw is not None else []):
        if not text_chars(ch.char) or not ch.content_steps:
            continue
        band=transform.ctc_band(ch,(ch.timestep+.5)/ch.content_steps)
        if not band:
            continue
        q,cy=band
        if not owner[0]<=cy<owner[1]:
            continue
        item=dict(char=ch.char,bbox=q,page_y=round(cy,3),
                  ocr_confidence=ch.prob,time_step=ch.timestep,
                  total_steps=ch.total_steps,content_steps=ch.content_steps,
                  source="raw_ctc_crop_replay")
        if window_index is not None:
            # A local anchor needs a distinct physical band on this track.
            # Reject padding and edge-clipped ink rather than guessing across
            # the window, a rule not applied to historical short-crop results.
            hits=[(j,p) for j,p in enumerate(region["bands"]) if p[1]<=cy<p[3]]
            if len(hits)!=1 or ch.prob<.70:
                continue
            j,p=hits[0]
            _,a,_,b=transform.page_bbox
            pitch=[e["local_glyph_height_px"] for e in region.get("count_evidence",())
                   if e.get("local_glyph_height_px")]
            nominal=float(np.median(pitch)) if pitch else p[2]-p[0]
            if p[1]<=a or p[3]>=b or p[3]-p[1]>1.27*nominal:
                continue
            item.update(window_index=window_index,ink_band_index=j,
                        source="raw_ctc_window_replay")
        signals.append(item)
    return signals


def _merge_window_signals(signals):
    bands={}
    for s in signals:
        bands.setdefault(s["ink_band_index"],[]).append(s)
    # Suppress contradictory readings and duplicate suggestions for one ink
    # band; repeated characters on distinct physical bands stay distinct.
    return sorted((max(v,key=lambda s:s["ocr_confidence"]) for v in bands.values()
                   if len({_key(s["char"]) for s in v})==1),key=lambda s:s["page_y"])


def _local_gap_candidates(region):
    """Flag one unassigned band between independently grounded local anchors."""
    bands=region.get("bands", ())
    alignment=region.get("alignment", ())
    chars=text_chars(region.get("text", ""))
    char_order={ix:i for i,(ix,_) in enumerate(chars)}
    priors=[e["local_glyph_height_px"] for e in region.get("count_evidence", ())
            if e.get("local_glyph_height_px")]
    if not priors or region.get("region_type") != "vertical_text":
        return []
    pitch=float(np.median(priors))
    result=[]
    for window in region.get("ctc_windows", ()):
        k=window.get("window_index")
        owner=window.get("ownership")
        geometry=window.get("geometry", {}).get("page_bbox")
        if k is None or not owner or not geometry or not (window.get("called") or window.get("cache_hit")):
            continue
        signals=window.get("signals", ())
        for left,right in zip(signals,signals[1:]):
            if any(s.get("source")!="raw_ctc_window_replay" or s.get("window_index")!=k
                   or s.get("ocr_confidence",0)<.70 for s in (left,right)):
                continue
            if (left.get("time_step") is None or right.get("time_step") is None or
                    left["time_step"]>=right["time_step"]):
                continue
            i,j=left.get("ink_band_index"),right.get("ink_band_index")
            if not isinstance(i,int) or not isinstance(j,int) or j!=i+2 or i<0 or j>=len(bands):
                continue
            a,q,b=bands[i],bands[i+1],bands[j]
            if not (a[1]<left["page_y"]<a[3]<q[1]<q[3]<b[1]<right["page_y"]<b[3]):
                continue
            if not (owner[0]<=a[1] and b[3]<=owner[1] and
                    geometry[1]<a[1] and b[3]<geometry[3]):
                continue
            # A detached full-size band on the same track, with no split,
            # clipped ink or other local count uncertainty in the interval.
            if not all(.45*pitch<=v[3]-v[1]<=1.27*pitch for v in (a,q,b)):
                continue
            widths=[v[2]-v[0] for v in (a,q,b)]
            if min(widths)<.65*max(widths) or max(v[0] for v in (a,q,b))>=min(v[2] for v in (a,q,b)):
                continue
            if max(v[0] for v in (a,q,b))-min(v[0] for v in (a,q,b))>.4*max(widths):
                continue
            interval=(a[1],b[3])
            overlap=lambda box: box and box[1]<interval[1] and interval[0]<box[3]
            if any(overlap(box) for index,box in enumerate(bands) if index not in (i,i+1,j)):
                continue
            if any(overlap(u.get("bbox")) for u in region.get("local_ink_uncertainties", ())):
                continue
            if any(overlap(u.get("bbox")) for u in region.get("partial_ranges", ())):
                continue
            if any(overlap(box) for box in region.get("clipped_ink", ())):
                continue
            if any(_joined_ink_split(region,v) for v in (a,q,b)):
                continue
            if any(e.get("crop_page_y") and any(
                    e["crop_page_y"][0]+start<interval[1] and
                    interval[0]<e["crop_page_y"][0]+end
                    for start,_cut,end,*_ in e.get("geometry", {}).get("splits", ()))
                   for e in region.get("count_evidence", ())):
                continue
            if any(s is not left and s is not right and interval[0]<=s.get("page_y",-math.inf)<interval[1]
                   for s in signals):
                continue
            rows=[]
            for sig,box in ((left,a),(right,b)):
                matches=[t for t in alignment if t.get("status")=="matched" and
                         t.get("alignment_source")=="ctc_and_ink" and t.get("bbox")==box and
                         t.get("ocr_confidence",0)>=.70 and t.get("char") and
                         _key(t["char"])==_key(sig["char"]) and not t.get("ctc_alternatives")]
                if len(matches)!=1:
                    break
                rows.append(matches[0])
            if len(rows)!=2 or char_order.get(rows[1]["text_index"],-2)!=char_order.get(rows[0]["text_index"],-1)+1:
                continue
            unexplained=[t for t in alignment if t.get("bbox")==q and t.get("char") is None
                         and t.get("text_index") is None and t.get("status")=="ambiguous"]
            if len(unexplained)!=1:
                continue
            intersects=lambda box: box and box[1]<q[3] and q[1]<box[3]
            if any(t is not unexplained[0] and (intersects(t.get("bbox")) or
                   any(intersects(box) for box in t.get("candidate_boxes", ()))) for t in alignment):
                continue
            anchor=lambda t,s: {"char":t["char"],"text_index":t["text_index"],"bbox":t["bbox"],
                                "page_y":s["page_y"],"ocr_confidence":s["ocr_confidence"]}
            result.append(dict(bbox=list(q),char=None,coordinate_basis="page_pixels",
                               source_region=region["region_id"],source="raw_ctc_window_replay",
                               window_index=k,left_anchor=anchor(rows[0],left),
                               right_anchor=anchor(rows[1],right),
                               reason="unexplained_ink_between_local_anchors"))
    return result


def align_page_regions(image, regions, *, ctc_budget=0, ctc_seconds=3., recognize=None):
    if recognize is None and ctc_budget>0:
        from .recognize import recognize_crop_with_ctc
        recognize=lambda a:recognize_crop_with_ctc(a,spatial_strict=True)
    cache={}
    started=time.perf_counter()
    calls=0
    short=[]
    long=[]
    def priority(r):
        return (r["status"]!="missing_risk",r["source"]!="formal_segment",
                r.get("expected_count_min")==r.get("expected_count_max"),
                r["recognized_char_count"])
    for r in sorted(regions,key=priority):
        r["local_gap_candidates"]=[]
        r.pop("ctc_geometry",None)
        r["ctc_signals"]=[]
        r["ctc_windows"]=[]
        r["ctc_reason"]=("ctc_not_requested" if ctc_budget<=0 else
                         "ctc_no_grounded_text" if not r["text"] or r["source"]=="uncovered_parent" else
                         "ctc_no_ink" if not r["bands"] else None)
        if r["ctc_reason"]:
            continue
        x,y,X,Y=r["bbox"]
        if Y-y<=8*(X-x):
            short.append((r,None,(y,Y,y,Y)))
        else:
            r["alignment"]=align_region(r)
            targets=[w for w in enumerate(r.get("windows",()))]
            if not targets:
                r["ctc_reason"]="ctc_geometry_unsuitable"
                continue
            for k,w in targets:
                long.append((r,k,w))
    def long_priority(job):
        r,k,(a,b,c,d)=job
        ambiguous=sum(t["status"]=="ambiguous" and t["text_index"] is not None
                      for t in r["alignment"])
        return (r.get("expected_count_min") is None, ambiguous==0,
                abs(len(r["bands"])-r["recognized_char_count"]),
                -ambiguous,k,priority(r))
    long.sort(key=long_priority)
    firsts={}
    for job in long: firsts.setdefault(id(job[0]),job)
    candidates=list(firsts.values())
    long=candidates+[j for j in long if j is not firsts[id(j[0])]]
    # Keep high-priority short risks ahead of the targeted long window.
    reserve=min(2,max(0,ctc_budget-1)) if long else len(short)
    if ctc_budget<=4:
        reserve=max(reserve,min(ctc_budget,sum(r["status"]=="missing_risk" for r,_,_ in short)))
        jobs=short[:reserve]+long[:1]+short[reserve:]+long[1:]
    else:
        # A bounded diagnostic share; maintain the short-region evaluation
        # and diversify windows instead of putting every long job after cap.
        share=min(len(long),max(1,ctc_budget//8))
        early=short[:max(reserve,ctc_budget-share)]
        jobs=early[:reserve]+long[:1]+early[reserve:]+long[1:share]
        jobs+=short[len(early):]+long[share:]
    for r,k,w in jobs:
        x,y,X,Y=r["bbox"]
        if k is None:
            fit,reason=([x,y,X,Y],(y,Y),None),None
        else:
            fit,reason=_long_ctc_window(image,r,w)
        out=dict(window_index=k,analysis_window=list(w),reason=reason,signals=[],called=False)
        r["ctc_windows"].append(out)
        if not fit:
            continue
        q,owner,effective=fit
        x,a,X,b=q
        crop=image[a:b,x:X]
        small=r["region_type"] in {"dual_left","dual_right","single_track"}
        prepared,transform=prepare_ctc_crop(crop,q,small=small)
        if not prepared.size or prepared.shape[1]>8*prepared.shape[0]:
            out["reason"]="ctc_geometry_unsuitable"
            continue
        geometry=dict(page_bbox=q,scaled_width=transform.scaled_width,
                      scaled_height=transform.scaled_height,padding=list(transform.padding),
                      rotation=transform.rotation,model_aspect=round(prepared.shape[1]/prepared.shape[0],4))
        out.update(geometry=geometry,ownership=list(owner),effective_ink_width_px=effective)
        key=(prepared.shape,prepared.dtype.str,hashlib.sha256(prepared).digest())
        if key not in cache:
            if calls>=ctc_budget:
                out["reason"]="ctc_budget_exhausted"
                continue
            if time.perf_counter()-started>=ctc_seconds:
                out["reason"]="ctc_time_limit"
                continue
            calls+=1
            out["called"]=True
            t=time.perf_counter()
            try:
                cache[key]=(recognize(prepared),None)
            except Exception:
                cache[key]=(None,"ctc_recognizer_failed")
            out["seconds"]=round(time.perf_counter()-t,5)
        else:
            out["cache_hit"]=True
        result,error=cache[key]
        signals=_owned_window_signals(result,transform,owner,r,k)
        out["signals"]=signals
        out["reason"]=error or ("ctc_no_usable_spatial_signal" if not signals else None)
        if k is None:
            r["ctc_geometry"]=geometry
        r["ctc_signals"].extend(signals)
    for r in regions:
        if r["ctc_windows"]:
            if r["ctc_windows"][0]["window_index"] is not None:
                r["ctc_signals"]=_merge_window_signals(r["ctc_signals"])
            if not r["ctc_signals"]:
                reasons={o["reason"] for o in r["ctc_windows"]}
                r["ctc_reason"]=next((q for q in ("ctc_recognizer_failed","ctc_no_usable_spatial_signal",
                    "ctc_time_limit","ctc_budget_exhausted","ctc_geometry_unsuitable","ctc_no_ink")
                    if q in reasons),"ctc_no_usable_spatial_signal")
        baseline=r.get("alignment") if r["ctc_windows"] and r["ctc_windows"][0]["window_index"] is not None else None
        aligned=align_region(r,r["ctc_signals"])
        if baseline and r["ctc_signals"]:
            # A window anchor cannot prove a chain of unobserved letters.
            # Keep ink-only mappings only when independently supported by the
            # original geometry; do not promote a gap made artificially unique
            # merely by one or two anchors elsewhere in a long column.
            known={a["text_index"]:(a["status"],a.get("bbox")) for a in baseline if a["text_index"] is not None}
            for a in aligned:
                if (a["text_index"] is not None and a["status"]=="matched"
                        and a["alignment_source"]=="ink_only"
                        and known.get(a["text_index"])!=("matched",a["bbox"])):
                    a.update(status="ambiguous",reason="window_anchor_does_not_verify_this_band",alignment_score=.28)
                elif a["status"]=="missing_candidate" and not any(
                        b["status"]=="missing_candidate" and b["bbox"]==a["bbox"] for b in baseline):
                    a.update(status="ambiguous",reason="window_context_insufficient_for_missing_position")
        r["alignment"]=aligned
        r["local_gap_candidates"]=_local_gap_candidates(r)
    return calls
