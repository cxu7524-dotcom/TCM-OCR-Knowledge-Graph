# -*- coding: utf-8 -*-
"""配伍段逐味抽取（通用入口，与具体页面无关）。

输入只有 OCR 块：由文本和阅读顺序确定「方题 → 配伍段 → 制法/服法边界」，
在段内按顺序逐味产出「组成」关系与待核记录。页面名、块编号、区域坐标、金标
都不进入本模块——它们只在评测阶段（tools/p51_step5c_contract.py）读取。

要点：
  - 标题可能出现在块内：配伍从标题**末尾**开始读同一块的剩余文字；
  - 截断发生在**字符位置**：遇制法/服法或下一处明确标题即止；
  - 同页多方按各自标题与范围归属，不合并；
  - 标题或边界存疑时写入待核，不猜。

药名口径沿用账本 ID 14：药名词表 + 繁简/异体等价（羗→羌、殼→壳），
同位置优先完整长词，逐味互不重叠，允许同块多味、共用剂量、无独立剂量。
"""
from __future__ import annotations

import re
from typing import Any, Dict, Iterable, List

from app.schemas import Block, Triple, source_hash_of
from extract.formula_segments import EQUIV, _Stream, _herb_hits, _starts, _DERIVATIVE, _composition, addition_start
from ocr.normalize import normalize_text

_TRANS = str.maketrans(EQUIV)

# 通用制法/服法边界（比 formula_segments._STOP 多认无剂量的「水搗碎温服」「共爲細末」等）
PREP = re.compile(
    r"(?:"
    # 引药边界：与 extract/formula_segments.py::_STOP 同义（不加引 / 引加），
    # 语义是「基本配伍到此结束，后面是引药与服法」。必须排在剂型/煎法之前，
    # 否则「引加生薑二錢…水煎熱服」会一路读到「水煎」才截断，把引药并进基本组成。
    r"不加引|引加"
    r"|(?:米湯|米汤|薑湯|姜汤|童便|井水|甘瀾水|甘澜水|東流水|东流水|長流水|长流水|水|酒)(?:[一二三四五六七八九十\d]+[钟鍾盏盞升合碗杯]?)?[^钱錢。，]{0,4}(?:搗|捣|研|磨|煎|煮|熬|調|调)"
    r"|(?:搗|捣)碎|(?:研|磨)(?:[为為爲])?末|(?:[为為爲])末"
    r"|每服|空心服|食[前后]服|(?:温|溫|熱|热|冷|凉|涼)服|煎服|(?:水|酒)煎[^钱錢]{0,4}服"
    r"|(?:右|上)[为為爲]|(?:右|上)(?:件|味)|共[为為爲捣搗]|共.{0,1}(?:細|细)末"
    r")")

def _prep_boundary(stream: _Stream, begin: int, limit: int) -> Dict[str, Any] | None:
    """在 [begin, limit) 内找最早的制法/服法位置（字符级）。"""
    for part in stream.parts:
        a, b = max(begin, part["start"]), min(limit, part["end"])
        if a >= b:
            continue
        m = PREP.search(stream.norm, a, min(limit, b + 12))
        if m and m.start() < b:
            # 仅跳过主治内的服法，不能因此漏掉同块药串之后的制法边界。
            if (re.match(r'^\s*(?:[專专主]治|治)', stream.norm[a:b])
                    and not _herb_hits(stream.norm[begin:m.start()])):
                continue
            pos = m.start()
            # 「木」常为「共」的 OCR 误字，整块制法不属于配伍。
            if pos == a + 1 and stream.norm[a:pos] == '木' and m.group(0).startswith(('捣碎', '搗碎')):
                pos = a
            return {"pos": pos, "cue": stream.norm[pos:m.end()][:12],
                    "line_id": part["block"].line_id, "block_ref": part["block"].block_ref}
    return None


def _evidence(source: dict) -> List[Dict[str, Any]]:
    """把每个规范化片段精确映回原文所在块，保留跨列的所有证据。"""
    return [dict(block_ref=s["block_ref"], line_id=s["line_id"], bbox=s["bbox"],
                 quote=s["text"], surface=s["text"], start=s["block_raw_range"][0],
                 end=s["block_raw_range"][1], mapping_precision=s["mapping_precision"])
            for s in source["sources"]]


def _scan_herbs(stream: _Stream, begin: int, end: int) -> List[Dict[str, Any]]:
    """与表格在同一规范化文本上扫描，不因药名跨列而改变匹配结果。"""
    out = []
    for pos, name in _herb_hits(stream.norm[begin:end]):
        source = stream.source(begin + pos, begin + pos + len(name))
        out.append({"herb": normalize_text(name).translate(_TRANS), "evidence": _evidence(source)})
    return out


def extract_composition(blocks: Iterable[Block], is_demo: bool = False) -> Dict[str, Any]:
    """OCR 块 → {segments, relations, pending}。不读页面名/金标。"""
    items = [b for b in blocks if isinstance(b, Block)]
    if not items:
        return {"page_id": "", "segments": [], "relations": [], "pending": []}
    stream = _Stream(items)
    starts = [s for s in _starts(stream) if s["name_norm"]
              and not s["name_norm"].startswith(('论曰', '論曰'))]
    segments: List[Dict[str, Any]] = []
    relations: List[Triple] = []
    pending: List[Dict[str, Any]] = []

    for idx, s in enumerate(starts):
        begin = s["end"]
        limit = starts[idx + 1]["start"] if idx + 1 < len(starts) else len(stream.norm)
        if _DERIVATIVE.match(stream.norm[begin:limit]):
            continue
        derivative = False
        for part in stream.parts:
            a, b = max(begin, part["start"]), min(limit, part["end"])
            if a >= b:
                continue
            text = stream.norm[a:b]
            if re.match(r'^\s*(?:主治|治)', text):
                continue
            if _DERIVATIVE.match(text):
                derivative = True
                break
            if _scan_herbs(stream, a, b):
                break
        if derivative:
            continue
        prep = _prep_boundary(stream, begin, limit)
        end = min(limit, prep["pos"]) if prep else limit
        # 复用方表配伍起点和终点，避免主治中的药名、药引或跨块的服法混入组成。
        span = _composition(stream, begin, limit, allow_single=True)
        if span:
            begin = span[0]
            end = min(end, span[1])
        elif (addition := addition_start(stream, begin, end)) is not None:
            end = addition
        name_src = stream.source(s["start"], s["end"])
        title = name_src["text"]
        herbs = _scan_herbs(stream, begin, end) if end > begin else []
        seg_blocks = sorted({s["line_id"] for h in herbs for s in h["evidence"]})
        segments.append({"index": idx, "title": title, "title_source": name_src,
                         "title_start": s["start"], "title_end": s["end"],
                         "begin": begin, "end": end, "limit": limit, "text": stream.norm[begin:end],
                         "boundary": prep, "herb_count": len(herbs),
                         "herb_blocks": seg_blocks,
                         "next_title": starts[idx + 1]["name_norm"] if idx + 1 < len(starts) else None})
        if not herbs:
            pending.append({"reason": "段内未识别到药名", "title": title,
                            "range": [begin, end], "text": stream.norm[begin:end][:60]})
        if prep is None and end == len(stream.norm):
            pending.append({"reason": "未见制法边界（段落到页尾）", "title": title,
                            "range": [begin, end]})
        if prep and not herbs:
            pending.append({"reason": "制法出现在配伍之前", "title": title,
                            "cue": prep["cue"], "range": [begin, prep["pos"]]})

        by_line = {b.line_id: b for b in items}
        for h in herbs:
            subject_ev = _evidence(name_src)
            rel_ev = h["evidence"]
            block = by_line[rel_ev[0]["line_id"]]
            for ev in subject_ev + rel_ev:
                b = by_line[ev["line_id"]]
                ev["source_hash"] = b.source_hash or source_hash_of("ocr", b.page_id, b.line_id, b.text)
            relations.append(Triple(
                page_id=block.page_id, bbox=list(block.bbox), line_id=block.line_id,
                quote=block.text, source_hash=rel_ev[0]["source_hash"],
                head=title, relation="组成", tail=h["herb"],
                evidence_refs=[ev["block_ref"] for ev in rel_ev], subject_rule="segment_scan",
                is_demo=is_demo, subject_evidence=subject_ev, relation_evidence=rel_ev))

    return {"page_id": stream.page_id, "segments": segments,
            "relations": relations, "pending": pending}
