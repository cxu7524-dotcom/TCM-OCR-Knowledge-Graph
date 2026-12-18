"""以版面锚点界定局部槽位。未收录的字串只能成为人工复核线索。"""

from __future__ import annotations

import re
from .schema import HAN
from .formula_rows import _DOSE, _ALLOWED_GAP, _PROCESSING, _SHARED

_SMALL = {"dual_right", "dual_left", "single_track"}


def slots(stream):
    spans, _ = stream.segment_index
    for i, (a, b, main) in enumerate(spans):
        if main.get("seg_type") != "large":
            continue
        end = b
        for j in range(i + 1, len(spans)):
            x, y, seg = spans[j]
            if end != x or seg.get("seg_type") not in _SMALL or seg["_block_ref"] != main["_block_ref"]:
                break
            end = y
        if end > b:
            yield a, b, end


def independent(text):
    dose = _DOSE.search(text)
    if (
        not dose
        or _SHARED.match(dose.group())
        or dose.group() == "等分"
        or not _ALLOWED_GAP.fullmatch(text[: dose.start()])
        or not _ALLOWED_GAP.fullmatch(text[dose.end() :])
    ):
        return None
    return dose


def _plausible(word):
    return (
        re.fullmatch(HAN + r"{2,6}", word)
        and not re.match(r"[半一二三四五六七八九十百两钱分厘枚片升合斤勺盏钟盅铢]", word)
        and not _DOSE.search(word)
        and not _PROCESSING.fullmatch(word)
        and not re.search("以上|共计|共用|方用|治|煎|服|适量|右研|若|不宜", word)
    )


def local_limits(stream, begin, end, herbs):
    """只有前槽恰为一味、量已闭合、同列下一独立大字确有配量时才隔离。"""
    limits, fragments = {}, set()
    located = {(begin + h["start"], begin + h["end"]) for h in herbs if h["method"] != "药量上下文待核"}
    paired = list(slots(stream))
    spans, index = stream.segment_index
    for (a, b, z), (x, y, t) in zip(paired, paired[1:]):
        if (
            a < begin
            or t > end
            or z != x
            or (a, b) not in located
            or spans[index[a]][2]["_block_ref"] != spans[index[x]][2]["_block_ref"]
        ):
            continue
        # 已有明确的下一味自会截断。这里只处理大字中有未收录前段的场景。
        first = min((p for p, q in located if x <= p < y), default=y)
        if not _plausible(stream.norm[x:first]):
            continue
        note = stream.norm[b:z]
        if not independent(note):
            # 仅有量词残片时，下一组的各量不能用作本味的独立确认依据。
            if re.fullmatch(r"[一二三四五六七八九十百半两钱分厘\d]", note):
                fragments.add(b - begin)
            continue
        nxt = stream.norm[y:t]
        qty = _DOSE.fullmatch(nxt)
        if not qty or (first < y and not (_SHARED.match(nxt) or nxt == "等分")):
            continue
        limits[b - begin] = z - begin
    return limits, fragments


def unknown_candidates(stream, formula):
    """只在已划定的配伍或待解析区诊断。未确认行保留原记录，按原文位置去重。"""
    limits = [
        r["source"]["normalized_range"]
        for r in formula["semantic_regions"]
        if r["kind"] in ("基础配伍", "配伍原文待解析")
    ]
    rows = formula["rows"]
    known = [r["herb"]["source"]["normalized_range"] for r in rows if r["herb"]["status"] == "已识别"]
    seen = set()

    def candidate(a, b, start, end, basis):
        word = stream.norm[a:b]
        if (
            not any(x <= a < b <= start < end <= y for x, y in limits)
            or (a, b) in seen
            or any(x < b and a < y for x, y in known)
            or not _plausible(word)
        ):
            return
        seen.add((a, b))
        herb = stream.source(a, b)
        src = herb["sources"][0]
        yield dict(
            kind="未知药材",
            status="待核",
            entry_id=formula["entry_id"],
            line_id=src["line_id"],
            page_id=stream.page_id,
            block_ref=src["block_ref"],
            quote=herb["text"],
            source=herb,
            dose_candidate=stream.source(start, end),
            basis=basis,
            reason="药名或边界缺少可靠词证，仅保留原文待核",
        )

    for a, b, z in slots(stream):
        m = independent(stream.norm[b:z])
        if m:
            yield from candidate(a, b, b + m.start(), b + m.end(), "同一列独立大字及连续小字量")
        elif _DOSE.fullmatch(stream.norm[b:z]) and (
            _SHARED.match(stream.norm[b:z]) or stream.norm[b:z] == "等分"
        ):
            first = min((x for x, y in known if a <= x < b), default=b)
            yield from candidate(a, first, b, z, "大字串未定名前段与共用夹注，范围及分组待核")
    for left, right in zip(known, known[1:]):
        start, stop = left[1], right[0]
        first = _DOSE.match(stream.norm, start, stop)
        if first:
            second = _DOSE.search(stream.norm, first.end(), stop)
            if second and second.end() == stop and independent(second.group()):
                yield from candidate(
                    first.end(), second.start(), second.start(), stop, "两味已定药之间有独立量词和未定名文字"
                )
