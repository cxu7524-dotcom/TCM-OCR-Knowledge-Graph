"""Evidence-only completeness checks for existing vertical OCR segments."""
from collections import defaultdict
import math
import time
import hashlib
from pathlib import Path

import cv2
import numpy as np


def _cjk_count(text):
    return sum("\u3400" <= c <= "\u9fff" or "\U00020000" <= c <= "\U000323af"
               for c in text)


def estimate_vertical_glyphs(image):
    """Return conservative pixel bands; unknown is not evidence of no text."""
    h, w = image.shape[:2]
    if w < 18 or h < 24 or not .85 <= h / w <= 10:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if int(gray.max()) - int(gray.min()) < 22:
        return None
    _, ink = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = ink.astype(bool)
    pad = max(1, round(.07 * w))
    ink = ink[:, pad:w-pad].copy()
    # A near-continuous vertical stroke is a likely ruling, not a glyph.
    ink[:, ink.mean(axis=0) > .76] = False
    rows = ink.sum(axis=1).astype(float)
    if rows.max() < max(4, .12 * w) or ink.mean() > .64:
        return None
    substantial = np.flatnonzero(rows >= max(3, .10 * w))
    if substantial.size < .35 * w:
        return None
    top, bottom = int(substantial[0]), int(substantial[-1]) + 1
    if bottom - top < .53 * w:
        return None
    low = np.flatnonzero(rows <= max(1.0, .15 * float(np.percentile(rows[top:bottom], 75))))
    runs = np.split(low, np.where(np.diff(low) > 1)[0] + 1)
    gaps = [int((s[0]+s[-1]+1)//2) for s in runs if len(s) >= max(2, round(.025*w))
            and top + .52*w <= (s[0]+s[-1]+1)//2 <= bottom - .52*w]
    cuts = []
    for gap in gaps:
        if gap - (cuts[-1] if cuts else top) >= .52*w:
            cuts.append(gap)
    edges = [top, *cuts, bottom]
    bands = list(zip(edges, edges[1:]))
    # An undecidable (e.g. touching, mixed-size or broken) run must abstain.
    if not all(.52*w <= b-a <= 1.95*w and rows[a:b].max() >= max(4,.16*w)
               for a,b in bands):
        return None
    count = len(bands)
    # A tall isolated band may be one tall glyph or two touching glyphs.
    upper = count + sum(b-a > 1.42*w for a,b in bands)
    return {"ranges": bands, "expected_count_min": count,
            "expected_count_max": upper, "estimated_count": count}


def _variants(crop):
    from .column_jiazhu import prepare_track_crop
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    gray = np.ascontiguousarray(gray)
    for name, work, scale in (
        ("gray_up3", gray, 3),
        ("clahe_up2", cv2.createCLAHE(2.0,(4,4)).apply(gray), 2),
        ("otsu_up2", cv2.threshold(gray,0,255,cv2.THRESH_BINARY | cv2.THRESH_OTSU)[1], 2)):
        yield name, prepare_track_crop(cv2.cvtColor(work, cv2.COLOR_GRAY2BGR),
                                       is_small=True, scale=scale, thin_mode="none")


def inspect_page_segments(image, blocks, *, reread=False, recognize=None,
                          alternative_model='', max_areas=8, max_calls=24, max_seconds=5.0):
    """Add compact segment evidence only. Never alter displayed OCR or geometry."""
    if image is None or image.size == 0:
        return 0,0
    if recognize is None:
        from .recognize import recognize_crop
        recognize = recognize_crop
    h,w = image.shape[:2]
    pending = []
    for block in blocks:
        for segment in block.segments or ():
            if segment.get("seg_type") not in {"large","single_track","dual_right","dual_left"}:
                continue
            box = segment.get("bbox")
            if not isinstance(box,(list,tuple)) or len(box) != 4:
                continue
            x1,y1,x2,y2 = box
            if not all(isinstance(n,int) for n in box) or not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
                continue
            crop = image[y1:y2,x1:x2]
            result = estimate_vertical_glyphs(crop)
            if result is None:
                continue
            before = str(segment.get("text") or "")
            observed = _cjk_count(before)
            minimum = result["expected_count_min"]
            if minimum <= observed:
                continue
            ranges = result.pop("ranges")
            segment["character_coverage"] = {
                **result, "recognized_char_count": observed,
                "ocr_confidence": segment.get("conf"),
                "coordinate_basis": "page_pixels",
                "estimation_method": "vertical_ink_bands_v1",
                "alignment": "undetermined",
                "bands": [[x1,y1+a,x2,y1+b] for a,b in ranges],
                "trigger_reasons": ["character_count_mismatch"],
                "needs_rerecognition": True, "requires_manual_review": True,
                "candidates": [], "adopted": False,
            }
            pending.append((minimum-observed, segment, crop, before))
    calls = 0
    cache = {}
    alt = None
    if reread and alternative_model:
        from .recognize import recognize_crop_with_ctc, resolve_rec_model, _resolve_rec_keys
        path = Path(alternative_model)
        if not path.is_absolute():
            path = Path(__file__).resolve().parents[1] / path
        primary = resolve_rec_model()[0]
        if path.is_file() and path.suffix.lower()==".onnx" and path.resolve()!=Path(primary).resolve() and not _resolve_rec_keys(str(path)):
            # Only an explicit, distinct local model with its own embedded
            # alphabet. A global keys override could decode it incorrectly.
            alt = path.resolve()
    start = time.monotonic()
    if reread and max_seconds > 0:
        for _,segment,crop,before in sorted(pending,key=lambda v:-v[0])[:max(0,max_areas)]:
            detail = segment["character_coverage"]
            grouped = defaultdict(list)
            def attempts():
                if alt:
                    from .column_jiazhu import prepare_track_crop
                    yield "gray_up2", prepare_track_crop(crop,is_small=True,scale=2,thin_mode="none"), str(alt)
                for method, prepared in _variants(crop):
                    yield method,prepared,"primary"
            for method,prepared,model in attempts():
                if time.monotonic()-start >= max_seconds:
                    break
                key = (model,method,prepared.shape,prepared.dtype.str,hashlib.sha256(prepared).digest())
                try:
                    if key not in cache:
                        if calls >= max_calls:
                            break
                        calls += 1
                        if model=="primary":
                            cache[key] = recognize(prepared)
                        else:
                            result = recognize_crop_with_ctc(prepared,rec_model=model)
                            cache[key] = result.text,result.conf
                    candidate, confidence = cache[key]
                    confidence = float(confidence or 0)
                except Exception:
                    continue
                candidate = str(candidate or "").strip()
                if not candidate or not math.isfinite(confidence):
                    continue
                count = _cjk_count(candidate)
                in_range = detail["expected_count_min"] <= count <= detail["expected_count_max"]
                compatible = (len(candidate) > len(before) and before and
                              (candidate.startswith(before) or candidate.endswith(before)))
                reason = ("length_outside_estimated_range" if not in_range else
                          "not_anchored_to_existing_ocr" if not compatible else
                          "same_model_requires_independent_evidence")
                grouped[candidate].append({"variant":method,"ocr_confidence":confidence,
                                          "count_match":in_range,"preserves_edge_text":bool(compatible),
                                          "model": Path(model).name,"reason":reason})
            def rank(item):
                _, reads = item
                first = reads[0]
                # Agreement across transforms is useful for ranking but is not
                # independent evidence. Confidence breaks ties only.
                return (first["count_match"],first["preserves_edge_text"],
                        len({x["model"] for x in reads}),len(reads),
                        sum(x["ocr_confidence"] for x in reads)/len(reads))
            detail["candidates"] = [{"text":text,"reads":reads,
                                     "independent_model_votes":len({x["model"] for x in reads})}
                                    for text,reads in sorted(grouped.items(),key=rank,reverse=True)]
    return len(pending),calls


def inspect_character_regions(image, blocks, direction, *, count=False, align=False,
                              ctc_budget=0, ctc_seconds=3., recognize_ctc=None):
    """Evidence for formal segments and ordinary columns without rewriting either."""
    from .character_regions import analysis_windows, build_character_regions, text_chars
    start = time.perf_counter()
    regions, audit = build_character_regions(blocks, image.shape, direction)
    out = []
    count = count or align
    # Broad same-page priors from eligible track widths; scale categories
    # separately and only use priors compatible with the local crop.
    widths=defaultdict(list)
    for region in regions:
        if region.source!="uncovered_parent":
            cat="small" if region.region_type in {"dual_left","dual_right","single_track"} else "large"
            widths[cat].append(region.bbox[2]-region.bbox[0])
    pitch={k:float(np.median(v))*(1.07 if k=="small" else .86)
           for k,v in widths.items() if len(v)>=4}
    for r in regions:
        x,y,X,Y = r.bbox
        crop = image[y:Y,x:X]
        windows = analysis_windows(crop)
        if count:
            cat="small" if r.region_type in {"dual_left","dual_right","single_track"} else "large"
            result=_count_region(crop,r,windows,pitch.get(cat))
            n=len(text_chars(r.text))
            lo,hi=result["expected_count_min"],result["expected_count_max"]
            status=("unavailable" if lo is None else "unassigned_ink" if r.source=="uncovered_parent"
                    else "missing_risk" if lo>n else "uncertain" if lo!=hi else "estimated")
            out.append({**r.to_dict(),**result,"status":status,"recognized_char_count":n,
                        "count_method":"multi_evidence_v1","score_type":"heuristic_not_probability",
                        "windows":[[y+a,y+b,y+c,y+d] for a,b,c,d in windows]})
            continue
        known, bands, uncertainty = [], [], []
        for a,b,c,d in windows:
            result = estimate_vertical_glyphs(crop[a:b])
            if result is None:
                uncertainty.append("no_reliable_legacy_bands")
                continue
            selected = [(a+i,a+j) for i,j in result["ranges"] if c <= a+(i+j)/2 < d]
            known.append((len(selected), len(selected)+sum(j-i>1.42*(X-x) for i,j in selected)))
            bands.extend([x,y+i,X,y+j] for i,j in selected)
        # A hard seam begins as explicitly partial: never treat the sum as exact.
        if any(a!=c or b!=d for a,b,c,d in windows):
            uncertainty.append("overlapping_windows_without_blank_seam")
        ok = bool(known) and not uncertainty
        lo = sum(a for a,_ in known) if ok else None
        hi = sum(b for _,b in known) if ok else None
        n = len(text_chars(r.text))
        status = ("unavailable" if not ok else "unassigned_ink" if r.source=="uncovered_parent"
                  else "missing_risk" if lo>n else "uncertain" if lo!=hi else "estimated")
        out.append({**r.to_dict(),"status":status,"recognized_char_count":n,
                    "expected_count_min":lo,"expected_count_max":hi,"estimated_count":lo,
                    "count_method":"vertical_ink_bands_v1","bands":bands,
                    "windows":[[y+a,y+b,y+c,y+d] for a,b,c,d in windows],
                    "uncertainty_reasons":sorted(set(uncertainty))})
    calls=0
    if align:
        from .character_alignment import align_page_regions
        calls=align_page_regions(image,out,ctc_budget=ctc_budget,ctc_seconds=ctc_seconds,
                                 recognize=recognize_ctc)
        if direction == "vertical-rtl":
            from .character_tail import add_tail_tracks
            add_tail_tracks(image, out)
    return {"version":1,"mode":"alignment" if align else "count" if count else "regions",
            "regions":out,"blocks":audit,
            "extra_ocr_calls":calls,"analysis_seconds":time.perf_counter()-start}


def _count_region(crop, region, windows, pitch_hint):
    from .character_count import estimate_glyph_count
    x,y,X,Y=region.bbox
    extent=X-x
    groups=[]
    bands=[]
    clipped=[]
    reasons=[]
    small=region.region_type in {"dual_left","dual_right","single_track"}
    count_windows=[]
    partial_ranges=[]
    local_ink_uncertainties=[]
    for k,(a,b,c,d) in enumerate(windows):
        scope=dict(window_index=k,crop_page_y=[y+a,y+b],owned_page_y=[y+c,y+d],
                   interval_scope="diagnostic_window_only",owned_bands=[])
        count_windows.append(scope)
        if k and c>a:
            right=windows[k-1][1]
            partial_ranges.append(dict(bbox=[x,y+a,X,y+max(c,right)],reason="hard_window_seam",
                                       seam_page_y=y+c,owner_windows=[k-1,k]))
        r=estimate_glyph_count(crop[a:b],pitch_hint=pitch_hint,small=small)
        if r is None:
            # Blank owned cores are not counted; unreadable cores are different.
            core=crop[c:d]
            if core.size and int(core.max())-int(core.min())<16:
                scope["state"]="blank_core"
                continue
            scope["state"]="unavailable_window"
            partial_ranges.append(dict(bbox=[x,y+c,X,y+d],reason="unavailable_window",
                                       owner_windows=[k]))
            reasons.append("unavailable_window")
            continue
        picked=[(i,j,k,l) for i,j,k,l in r["boxes"] if c <= a+(j+l)/2 < d]
        removed=len(r["boxes"])-len(picked)
        lo=max(0,r["expected_count_min"]-removed)
        hi=max(len(picked),r["expected_count_max"]-removed)
        owned=[[x+i,y+a+j,x+v,y+a+l] for i,j,v,l in picked]
        scope.update(state="candidate_bands",owned_bands=owned,
                     # Crop intervals include overlap and are not additive.
                     crop_interval=[r["expected_count_min"],r["expected_count_max"]],
                     hypothesis_counts=r["evidence"]["candidate_counts"])
        r["evidence"].update(window_index=k,crop_page_y=[y+a,y+b])
        groups.append((lo,hi,len(picked),r))
        bands.extend(owned)
        for (_,l,_,h),q in zip(picked,owned):
            if "unsplit_joined_ink" in r["uncertainty_reasons"] and h-l>1.62*r["evidence"]["local_glyph_height_px"]:
                local_ink_uncertainties.append(dict(bbox=q,reason="joined_ink_local_count_uncertain",
                                                    window_index=k))
        clipped.extend([x,y+a+i,X,y+a+j] for i,j in r["clipped"] if c<=a+(i+j)/2<d)
        reasons.extend(r["uncertainty_reasons"])
    if not groups:
        return dict(expected_count_min=None,expected_count_max=None,estimated_count=None,
                    count_confidence=None,bands=[],clipped_ink=[],count_evidence=[],
                    count_windows=count_windows,partial_ranges=partial_ranges,
                    local_ink_uncertainties=local_ink_uncertainties,
                    uncertainty_reasons=sorted(set(reasons)|{"no_reliable_ink"}))
    # Ownership is disjoint. Duplicate suggestions crossing a hard seam can
    # nevertheless have adjacent centers; keep only the wider common ink band.
    bands.sort(key=lambda q:q[1]+q[3])
    dedup=[]
    for q in bands:
        if dedup:
            p=dedup[-1]
            overlap=min(p[3],q[3])-max(p[1],q[1])
            if overlap>.5*min(p[3]-p[1],q[3]-q[1]):
                if q[3]-q[1]>p[3]-p[1]: dedup[-1]=q
                reasons.append("window_duplicate_removed")
                continue
        dedup.append(q)
    overlap=len(bands)-len(dedup)
    partial="unavailable_window" in reasons or any(a!=c or b!=d for a,b,c,d in windows)
    if partial:
        reasons.append("partial_windows")
    lo=max(0,sum(p[0] for p in groups)-overlap)
    hi=max(len(dedup),sum(p[1] for p in groups)-overlap)
    return dict(expected_count_min=None if partial else lo,expected_count_max=None if partial else hi,
                estimated_count=None if partial else len(dedup),
                count_confidence=None if partial else min(p[3]["count_confidence"] for p in groups),
                bands=dedup,clipped_ink=clipped,count_windows=count_windows,partial_ranges=partial_ranges,
                local_ink_uncertainties=local_ink_uncertainties,
                uncertainty_reasons=sorted(set(reasons)),count_evidence=[p[3]["evidence"] for p in groups])
