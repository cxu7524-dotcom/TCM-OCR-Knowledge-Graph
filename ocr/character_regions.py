"""Page-coordinate character analysis regions, separate from OCR segments."""
from dataclasses import asdict, dataclass, replace
import unicodedata

import cv2
import numpy as np


TRACKS = {"large", "single_track", "dual_right", "dual_left"}
NON_TEXT = {"spine", "page_number", "page_no", "decoration", "ruling",
            "table_cell", "header", "footer", "margin_note", "image", "seal"}
VERTICAL = {"vertical-rtl", "vertical-ltr"}


@dataclass(frozen=True)
class Region:
    region_id: str
    block_ref: str
    line_id: str
    bbox: tuple
    text: str
    source: str
    region_type: str
    source_segment_index: int | None = None
    region_confidence: float | None = None
    group_id: str | None = None
    coordinate_basis: str = "page_pixels"

    def to_dict(self):
        row = asdict(self)
        row["bbox"] = list(self.bbox)
        return row


def text_chars(text):
    """Retain code point indices into original text, including supplementary Han."""
    return [(i, c) for i, c in enumerate(text) if unicodedata.category(c)[0] in "LN"]


def _box(value, w, h):
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        return None
    if not all(type(v) is int for v in value):
        return None
    x, y, X, Y = value
    return tuple(value) if 0 <= x < X <= w and 0 <= y < Y <= h else None


def _area(q):
    return (q[2]-q[0])*(q[3]-q[1])


def _overlap(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def build_character_regions(blocks, image_shape, direction):
    """Segments win; only vertically disjoint gaps of segmented parents are inspected."""
    h, w = image_shape[:2]
    regions, blocks_audit = [], []
    occupied = []
    for i, b in enumerate(blocks):
        ref = b.block_ref or b.line_id or f"block-{i}"
        row = dict(block_ref=ref, line_id=b.line_id, eligible=False, entered=False, reasons=[])
        blocks_audit.append(row)
        if b.evidence_role or b.kind in NON_TEXT or b.col_id < 0:
            row["reasons"].append("non_body_or_evidence_block")
            continue
        if direction not in VERTICAL:
            row["reasons"].append("unconfirmed_vertical_direction")
            continue
        box = _box(b.bbox, w, h)
        if box is None:
            row["reasons"].append("invalid_or_outside_page_bbox")
            continue
        x, y, X, Y = box
        if not text_chars(b.text):
            row["reasons"].append("no_recognized_text")
            continue
        row["eligible"] = True
        accepted = []
        if b.segments:
            claimed = []
            for j, s in enumerate(b.segments):
                q = _box(s.get("bbox"), w, h) if isinstance(s, dict) else None
                if q is None:
                    row["reasons"].append(f"invalid_segment_bbox:{j}")
                    continue
                # Do not analyze stray coordinates as part of another column.
                if _overlap(box, q) < .85*_area(q):
                    row["reasons"].append(f"segment_outside_parent:{j}")
                    continue
                claimed.append(q)
                typ = s.get("seg_type")
                if typ not in TRACKS:
                    row["reasons"].append(f"unsupported_segment:{j}")
                    continue
                if any(_overlap(q, p.bbox) > .32*min(_area(q), _area(p.bbox))
                       for p in accepted):
                    row["reasons"].append(f"occupied_segment:{j}")
                    continue
                accepted.append(Region(f"{ref}:s{j}", ref, b.line_id, q,
                                       str(s.get("text") or ""), "formal_segment", typ,
                                       j, s.get("conf"), s.get("group_id")))
            # Preserve each track's own reading order and the recorded formal
            # boxes. Clip only diagnostic crops if a paired track overlaps.
            for right in [r for r in accepted if r.region_type=="dual_right" and r.group_id]:
                for left in [r for r in accepted if r.region_type=="dual_left" and r.group_id==right.group_id]:
                    if not _overlap(left.bbox,right.bbox):
                        continue
                    lx,ly,LX,LY=left.bbox
                    rx,ry,RX,RY=right.bbox
                    if lx<rx<LX<RX:
                        seam=(rx+LX)//2
                        accepted[accepted.index(left)]=replace(left,bbox=(lx,ly,seam,LY))
                        accepted[accepted.index(right)]=replace(right,bbox=(seam,ry,RX,RY))
                        break
            # A gap is unassigned ink, not an empty string known to be a miss.
            # Reserve even unsupported segments and do not guess if any box is invalid.
            if accepted and not any(r.startswith(("invalid_segment_bbox", "segment_outside_parent"))
                                    for r in row["reasons"]):
                end = y
                for j, (a, z) in enumerate(sorted([(max(y, q[1]), min(Y, q[3]))
                                                     for q in claimed]+[(Y,Y)])):
                    if a-end >= max(14, round(.43*(X-x))):
                        accepted.append(Region(f"{ref}:gap{j}", ref, b.line_id,
                                               (x,end,X,a), "", "uncovered_parent", "unassigned_ink"))
                    end = max(end,z)
        else:
            n = len(text_chars(b.text))
            ratio = (Y-y)/(X-x)
            if ratio < (.48 if n == 1 else .83):
                row["reasons"].append("layout_ambiguous")
            else:
                typ = "isolated_glyph" if n==1 and ratio < 1.6 else ("short_text" if n<=2 else "vertical_text")
                accepted.append(Region(f"{ref}:bbox", ref, b.line_id, box, b.text,
                                       "block_bbox", typ, region_confidence=b.conf))
        # Segmented regions are handled first across blocks as well.
        occupied.append((bool(b.segments), i, accepted))
    used = []
    by_index = {}
    for _, i, accepted in sorted(occupied,key=lambda t:(not t[0],t[1])):
        rows = []
        for r in accepted:
            if any(other.block_ref != r.block_ref and
                   _overlap(r.bbox, other.bbox) > .60*min(_area(r.bbox), _area(other.bbox))
                   for other in used):
                blocks_audit[i]["reasons"].append(f"overlapping_block_evidence:{r.region_id}")
                continue
            used.append(r)
            rows.append(r)
        by_index[i] = rows
        blocks_audit[i]["entered"] = any(r.source != "uncovered_parent" for r in rows)
    for i in range(len(blocks_audit)):
        regions.extend(by_index.get(i, ()))
    return regions, blocks_audit


def analysis_windows(crop, *, max_aspect=8.):
    """Prefer complete blank seams. When none exist, use overlap with disjoint cores."""
    h, w = crop.shape[:2]
    if h <= max_aspect*w:
        return [(0,h,0,h)]
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    _, ink = cv2.threshold(gray,0,1,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    ink[:, ink.mean(axis=0) > .72] = 0
    rows = ink.sum(axis=1)
    edges = [0]
    hard = set()
    limit = max(1, round(max_aspect*w))
    while h-edges[-1] > limit:
        start = edges[-1]
        candidates = np.flatnonzero(rows[start+limit//2:start+limit] <= max(1,.025*w))
        runs = np.split(candidates,np.where(np.diff(candidates)>1)[0]+1)
        seams = [int((v[0]+v[-1])//2)+start+limit//2 for v in runs
                 if len(v) >= max(2,round(.035*w))]
        # Use an earlier supported gutter rather than creating a tiny tail.
        # Never turn an ink crossing into a supposedly blank seam.
        tail_floor=max(2,round(1.9*w))
        balanced=[q for q in seams if h-q>=tail_floor]
        end=min(h-tail_floor,start+limit)
        begin=start+limit//2
        if not balanced and end-begin>=max(2,round(.035*w)):
            # A side ruling can leave two or three pixels on every row
            # despite a real gutter. Require a blank under *both* existing
            # ink hypotheses, and low raw ink after the full-height rule mask.
            from .character_count import _ink
            primary=_ink(gray,False).mask
            adaptive=_ink(gray,True).mask
            blank=~(primary[begin:end] | adaptive[begin:end]).any(axis=1)
            eligible=np.flatnonzero(blank & (rows[begin:end]<=max(2,round(.05*w))))
            good=np.split(eligible,np.where(np.diff(eligible)>1)[0]+1)
            balanced=[begin+int((v[0]+v[-1])//2) for v in good
                      if len(v)>=max(3,round(.040*w))]
        supported=balanced or seams
        seam=supported[-1] if supported else start+limit
        if not supported:
            hard.add(seam)
        edges.append(seam)
    edges.append(h)
    overlap = max(2, round(.7*w))
    return [(max(0,a-(overlap if a in hard else 0)),
             min(h,b+(overlap if b in hard else 0)),a,b) for a,b in zip(edges,edges[1:])]
