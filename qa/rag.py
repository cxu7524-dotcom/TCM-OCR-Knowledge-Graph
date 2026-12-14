# -*- coding: utf-8 -*-
"""
qa/rag.py —— 检索增强生成（RAG）主流程

链路：
    用户问题
      → 语义向量检索（qa/index.SemanticIndex，本机 bge-m3）
      → 相似度阈值过滤（绝对阈值 + 相对阈值，压掉低相关噪声）
      → 拼专业提示词（qa/prompt，含原文片段与引用编号）
      → 本机大模型生成（qa/llm_client，qwen2.5:7b）
      → 解析答案中的 [编号]，映射回 page_id / line_id / bbox / 原文
      → 输出 Answer（带 sources 出处、retrieval 元信息、免责声明）

三条硬约束：
  1. **有依据就一定给得出出处**：每个 [编号] 都能点回具体的书 / 页 / 行；
  2. **没依据也不装懂**：检索不到时明确写「本古籍库未检索到直接依据」，
     再给通用中医常识，不伪装成古籍原文；
  3. **输出边界不放宽**：个人诊疗、剂量、疗效类问题一律拒答。

与旧的抽取式链路的关系：本模块是**新增并行的通道**，旧链路（qa/generate.py）
保持不变，供评测与回归使用；/api/qa 默认走本模块，可用 TCM_RAG_ENABLED=0 回退。
"""

from __future__ import annotations

import logging
from dataclasses import replace
import re
from typing import Dict, List, Optional, Tuple

from app.config import CONFIG
from app.schemas import Answer, Block, Evidence, norm_for_match

from . import corpus_search
from . import kb
from . import llm_client, translation
from . import prompt as prompt_mod
from .disclaimer import DISCLAIMER, out_of_scope_note, wrap
from .index import get_index
from .kb import Passage, book_of
from .refuse import is_out_of_scope
from .retrieve import hybrid_retrieve

logger = logging.getLogger("tcm.rag")

_CITE_RE = re.compile(r"\[(\d{1,2})\]")

# 字面锚点用的"功能词"二元组：这些不算实词，命中它们不代表内容相关
_FILLER_BIGRAMS = {
    "什么", "怎么", "如何", "可以", "为什", "哪些", "介绍", "一下", "帮我", "请问",
    "的是", "是什", "么样", "怎样", "有什", "么好", "应该", "需要", "用来", "关于",
    "有关", "这个", "那个", "我们", "你们", "他们", "一个", "以及", "或者", "么办",
}


def _anchor_hits(query: str, text: str, extras: Optional[List[str]] = None) -> int:
    """查询与原文共享的实词二元组个数（去功能词），用于过滤纯语义误命中。

    extras 是查询扩展出来的古籍用词（如「失眠→不寐」），命中它们同样算锚点，
    否则扩展检索回来的段落会因为原文没有现代词而被误杀。
    """
    q = norm_for_match(query)
    t = norm_for_match(text)
    if not t:
        return 0
    n = 0
    if len(q) >= 2:
        grams = {q[i:i + 2] for i in range(len(q) - 1)} - _FILLER_BIGRAMS
        n += sum(1 for g in grams if g in t)
    for term in (extras or []):
        tt = norm_for_match(term)
        if len(tt) >= 2 and tt in t:
            n += 1
    return n


# 现代词 → 古籍用词。古籍里很少出现"失眠""腹泻"这类现代说法，
# 不做映射时向量检索会因为用词不同而漏召回。
_SYNONYMS = {
    "失眠": ["不寐", "不得眠", "目不瞑"],
    "睡眠": ["寐", "卧"],
    "腹泻": ["泄泻", "下利", "下痢", "溏泄"],
    "拉肚": ["泄泻", "下利"],
    "便秘": ["大便不通", "燥结", "不便"],
    "咳嗽": ["咳逆", "嗽"],
    "气喘": ["喘", "哮"],
    "发热": ["身热", "壮热", "潮热", "发热"],
    "发烧": ["身热", "壮热", "发热"],
    "头痛": ["头风", "头疼"],
    "头晕": ["眩", "眩晕", "冒"],
    "高血压": ["眩晕", "肝阳", "上亢"],
    "糖尿病": ["消渴", "三消"],
    "心悸": ["惊悸", "怔忡", "心动悸"],
    "呕吐": ["呕", "吐"],
    "水肿": ["浮肿", "水气", "肿满"],
    "黄疸": ["黄疸", "疸"],
    "中风": ["中風", "卒中", "偏枯"],
    "风湿": ["痹", "历节", "痺"],
    "关节痛": ["痹", "历节"],
    "月经": ["经水", "月水", "天癸", "月信"],
    "怀孕": ["妊娠", "胎", "妊"],
    "孕妇": ["妊娠", "胎前", "妊妇"],
    "产后": ["产后", "產後", "蓐"],
    "小儿": ["婴", "幼", "小儿"],
    "胃痛": ["胃脘痛", "心痛", "胃气"],
    "肚子疼": ["腹痛", "腹中痛"],
    "出血": ["血证", "吐血", "衄血", "下血"],
    "疮": ["疮疡", "痈", "疖"],
    "上火": ["火热", "火证", "热证"],
    "痰": ["痰饮", "痰"],
    "抑郁": ["郁证", "郁"],
    "水肿": ["浮肿", "水气"],
}


def _expand_query(query: str) -> Tuple[str, List[str]]:
    """返回（扩展后的检索串, 命中的古籍等价词）。"""
    q = (query or "").strip()
    extras: List[str] = []
    for modern, classics in _SYNONYMS.items():
        if modern in q:
            extras.extend(classics)
    if not extras:
        return q, []
    uniq = list(dict.fromkeys(extras))
    return f"{q} {' '.join(uniq)}", uniq


def _search_question(query: str, history: Optional[List[dict]]) -> str:
    if not re.match(r"^(?:那(?:么|它|这|该)?|它|其|该方|该药|这(?:味|个|一|方))", query):
        return query
    for turn in reversed(history or []):
        if isinstance(turn, dict) and turn.get("role") == "user":
            previous = str(turn.get("content") or "").strip()
            if previous:
                return f"{previous[:180]} {query}"
    return query


# ------------------------------------------------------------------
# 检索
# ------------------------------------------------------------------

def retrieve(query: str, top_k: Optional[int] = None,
             page_id: Optional[str] = None,
             scope: str = "library",
             relative_keep: Optional[float] = None, allowed_page_ids=None,
             snapshot_blocks=None) -> Tuple[List[Tuple[object, float]], Dict[str, object]]:
    """语义检索 + 阈值过滤。返回（命中段落+分数, 检索元信息）。"""
    k = int(top_k or CONFIG.rag.top_k)
    meta: Dict[str, object] = {
        "mode": "semantic-rag",
        "embed_model": CONFIG.embed.model,
        "llm_model": CONFIG.llm.model,
        "top_k": k,
        "min_score": CONFIG.rag.min_score,
        "scope": scope,
        "hits": 0,
        "top_score": 0.0,
        "has_evidence": False,
    }
    idx = get_index()
    st = idx.status()
    meta["index"] = {"vectors": st.get("vectors", 0), "stale": st.get("stale", True),
                     "dim": st.get("dim", 0), "health": st.get("health", "")}
    if not CONFIG.rag.enabled or not idx.available() or st.get("stale"):
        meta["note"] = "语义索引不可用，本次未做向量检索"
        return [], meta

    try:
        search_q, extras = _expand_query(query)
        if extras:
            meta["expanded_terms"] = extras
        allowed = None if allowed_page_ids is None else set(allowed_page_ids)
        if scope == "page" and page_id:
            allowed = {page_id} if allowed is None else allowed & {page_id}
        kwargs = {} if allowed is None else {"allowed_page_ids": allowed}
        raw = idx.search(search_q, top_k=max(k * 3, 12), **kwargs)
    except Exception as exc:
        meta["note"] = f"检索异常：{type(exc).__name__}"
        return [], meta

    if snapshot_blocks is not None:
        def in_snapshot(ps):
            blocks = snapshot_blocks.get(getattr(ps, "page_id", ""), [])
            return bool(ps.blocks) and all(
                b.page_id == ps.page_id and any(
                    current.page_id == ps.page_id and current.block_ref == b.block_ref
                    and current.to_dict() == b.to_dict() for current in blocks)
                for b in ps.blocks)
        raw = [(ps, score) for ps, score in raw if in_snapshot(ps)]

    if scope == "page" and page_id:
        raw = [(ps, s) for ps, s in raw if getattr(ps, "page_id", "") == page_id]

    if not raw:
        meta["note"] = "知识库中未检索到任何段落"
        return [], meta

    top = float(raw[0][1])
    keep = float(relative_keep if relative_keep is not None else CONFIG.rag.relative_keep)
    floor = max(float(CONFIG.rag.min_score), top * keep)
    above = [(ps, s) for ps, s in raw if float(s) >= floor]

    # 字面锚点：语义分数过线还不够，必须至少共享一个实词二元组。
    # 目的是压掉"读起来语义相近、实际毫无关系"的误命中（如"写一首春天的诗"命中古籍）。
    kept: List[Tuple[object, float]] = []
    dropped = 0
    for ps, s in above:
        if _anchor_hits(query, getattr(ps, "text", ""), extras) >= 1:
            kept.append((ps, s))
        else:
            dropped += 1
    kept = kept[:k]
    meta.update({
        "hits": len(kept),
        "top_score": round(top, 4),
        "floor": round(floor, 4),
        "relative_keep": round(keep, 4),
        "has_evidence": bool(kept),
        "candidates": len(raw),
        "anchor_dropped": dropped,
    })
    if not kept:
        if above and dropped:
            meta["note"] = (f"{len(above)} 条过相似度阈值，但均无实词锚点重合，"
                            "判定为知识库无相关原文")
        else:
            meta["note"] = (f"最高相似度 {top:.2f} 低于阈值 {floor:.2f}，"
                            "判定为知识库无相关原文")
    return kept, meta


def _fallback_passages(query: str, blocks: List[Block], graph_evidences: List[Evidence],
                       top_k: int, is_demo: bool) -> Tuple[List[Tuple[Passage, float]], str]:
    """Keep keyword and graph matches in the same grounded generation pipeline."""
    if not blocks:
        return [], "keyword"
    by_location = {(b.page_id, b.line_id, b.source_hash): b for b in blocks}
    for method, candidates in (
        ("graph", lambda: graph_evidences),
        ("keyword", lambda: hybrid_retrieve(query, blocks, top_k=top_k, is_demo=is_demo)),
    ):
        hits = []
        seen = set()
        for evidence in candidates():
            loc = (evidence.page_id, evidence.line_id, evidence.source_hash)
            block = by_location.get(loc)
            if loc in seen or block is None or not evidence.quote or evidence.quote not in block.text:
                continue
            seen.add(loc)
            hits.append((Passage(block.block_ref or block.line_id, block.page_id,
                                 book_of(block.page_id), evidence.quote, block.text_norm,
                                 [block]), evidence.score))
            if len(hits) >= top_k:
                break
        if hits:
            return hits, method
    return [], "keyword"


# ------------------------------------------------------------------
# 证据与出处
# ------------------------------------------------------------------

def _flat(text: str) -> str:
    """展示用：把原文里的换行压成空格，保持内容不变但排版连续。"""
    return re.sub(r"\s*\n\s*", " ", str(text or "")).strip()


def _passage_payload(ps, score: float, index: int, cited: bool, *, query: str = "") -> Dict[str, object]:
    """把段落整理成前端可直接渲染的出处对象（优先以最命中行锚定 bbox）。"""
    blocks = list(getattr(ps, "blocks", []) or [])
    first = blocks[0] if blocks else None
    last = blocks[-1] if blocks else None
    anchor = corpus_search._best_matching_block(ps, query) if query and blocks else first
    if anchor is None:
        anchor = first
    line_span = ""
    if first is not None:
        line_span = first.line_id if (last is None or last.line_id == first.line_id) \
            else f"{first.line_id}–{last.line_id}"
    payload: Dict[str, object] = {
        "index": index,
        "book": getattr(ps, "book", ""),
        "book_id": getattr(ps, "book_id", "") or "",
        "page_no": getattr(ps, "page_no", None),
        "page_id": getattr(ps, "page_id", ""),
        "line_id": getattr(anchor, "line_id", ""),
        "line_span": line_span,
        "quote": _flat(getattr(ps, "text", "")),
        "bbox": list(getattr(anchor, "bbox", []) or []),
        "source_hash": getattr(anchor, "source_hash", ""),
        "score": round(float(score), 4),
        "cited": bool(cited),
        "blocks": len(blocks),
        "source_kind": getattr(ps, "source_kind", "ocr") or "ocr",
    }
    if hasattr(ps, "cite_label"):
        payload["label"] = ps.cite_label()
    return payload


def _evidence_of(ps, score: float, is_demo: bool, *, query: str = "") -> Optional[Evidence]:
    """取段落中最直接命中的原文块作为可溯源证据（quote 必须是原文片段，能回原文命中）。"""
    blocks = [b for b in (getattr(ps, "blocks", []) or []) if getattr(b, "text", "")]
    if not blocks:
        return None
    b = corpus_search._best_matching_block(ps, query) if query else blocks[0]
    if b is None:
        b = blocks[0]
    return Evidence(
        page_id=getattr(b, "page_id", getattr(ps, "page_id", "")),
        bbox=list(getattr(b, "bbox", []) or []),
        line_id=getattr(b, "line_id", ""),
        quote=getattr(b, "text", ""),
        source_hash=getattr(b, "source_hash", ""),
        score=round(float(score), 4),
        block_ref=getattr(b, "block_ref", "") or "",
        channel="vector", role="relation", is_demo=is_demo,
    )


def _verify(evidence: Evidence, passages: List) -> bool:
    """轻量回原文校验：quote 必须能在所属段落原文中命中。"""
    q = norm_for_match(evidence.quote)
    if not q:
        return False
    for ps in passages:
        if getattr(ps, "page_id", "") == evidence.page_id and \
                q in norm_for_match(getattr(ps, "text", "")):
            return True
    return False


def _cited_indexes(text: str, upper: int) -> List[int]:
    """从答案里解析 [编号]，去重保序，只保留有效范围。"""
    out: List[int] = []
    for m in _CITE_RE.finditer(text or ""):
        try:
            n = int(m.group(1))
        except ValueError:
            continue
        if 1 <= n <= upper and n not in out:
            out.append(n)
    return out


def _clean_citations(text: str, upper: int) -> str:
    """清理答案里的引用标注，保证"标了 [n] 就真的有第 n 条出处"：

      1. 超出来源范围的 [n]（模型幻觉出的编号）直接删除；
      2. 「（据中医常识）」等常识句里的 [n] 删除——常识不是古籍原文，不许引用。
    """
    if not text:
        return text
    # 按句切分（保留分隔符），常识句整体去引
    parts = re.split(r"(?<=[。！？；\n])", text)
    out: List[str] = []
    for seg in parts:
        if "中医常识" in seg or "据中医常识" in seg:
            seg = _CITE_RE.sub("", seg)
        else:
            seg = _CITE_RE.sub(
                lambda m: m.group(0) if 1 <= int(m.group(1)) <= upper else "", seg)
        out.append(seg)
    return "".join(out)


# 三档回答模式：只改检索广度与生成方式，输出边界（拒答规则）三档一致
EXPERT_CHECK = True          # 专家模式答完再自查一遍（多一次模型调用）

_MODE_CFG = {
    "fast": {"label": "快速", "top_k": 4, "max_citations": 3, "llm": False},
    "standard": {"label": "标准", "top_k": None, "max_citations": None, "llm": True},
    "expert": {"label": "专家", "top_k": 12, "max_citations": 6, "llm": True,
               "relative_keep": 0.60},
}


def _split_sentences(text: str) -> List[str]:
    """粗分句：按句末标点与换行切开，够用来点数与定位。"""
    parts = re.findall(r"[^。！？；\n]+[。！？；]?", str(text or ""))
    return [p.strip() for p in parts if p.strip()]


def _head(sentence: str) -> str:
    """去掉句首的项目符号、序号、引用编号、「（据中医常识）」，好拿句子开头做比对。"""
    h = sentence.strip()
    for _ in range(5):
        h2 = re.sub(r"^(?:[·•*\-—]+\s*|\d{1,2}[.、)）]?\s*|\[\d+\]\s*"
                    r"|（据中医常识）|\(据中医常识\)|[：:，,、]\s*)+", "", h)
        if h2 == h:
            break
        h = h2
    return h


def _self_check(question: str, hits, text: str) -> Tuple[str, Dict[str, object]]:
    """专家模式第二遍：让模型回查哪些句子原文不支持，就地标〔未核〕。

    三条规矩，都是为了「宁可少标，不要错标」：
      1. 只按句首匹配，不按句子中间的字去撞——否则会把标注插进书名、页码里；
      2. 作者自己标了「（据中医常识）」的句子不再重复标注；
      3. 定位不到的只记账不硬标，统计里如实写「已改写、未能定位」。
    """
    parts = re.split(r"([。！？；\n])", str(text or ""))   # 偶数位是句子，奇数位是分隔符
    idxs = [i for i in range(0, len(parts), 2) if parts[i].strip()]
    sents = [parts[i] for i in idxs]
    stat: Dict[str, object] = {"ran": False, "sentences": len(sents), "cited": 0,
                               "common_sense": 0, "flagged": 0, "marked": 0,
                               "flagged_common": 0, "note": "", "ok": False}
    valid = set(range(1, len(hits) + 1))
    for s in sents:
        marks = [int(m) for m in re.findall(r"\[(\d+)\]", s)]
        if any(m in valid for m in marks):
            stat["cited"] = int(stat["cited"]) + 1
        elif "据中医常识" in s:
            stat["common_sense"] = int(stat["common_sense"]) + 1

    raw = llm_client.chat_messages(
        prompt_mod.build_check_messages(question, hits, text),
        temperature=0.0, max_tokens=400)
    stat["ran"] = bool(raw)
    if not raw:
        stat["note"] = "自查未执行：模型没有回应"
        return text, stat

    flagged: List[str] = []
    for line in str(raw).splitlines():
        line = line.strip().strip("-·•* ").strip().replace("｜", "|")
        if "|" in line:
            head, _, body = line.partition("|")
            if head.strip().startswith("无据"):
                body = body.strip().strip("「」『』\"“”")
                if body and body not in flagged:
                    flagged.append(body)
        elif line.startswith("无据"):
            body = line[2:].strip().strip("：: 「」『』\"“”")
            if body and body not in flagged:
                flagged.append(body)

    if not flagged:
        stat["ok"] = "全部有据" in str(raw)
        stat["note"] = "自查通过：答案句子都能被原文支持" if stat["ok"] else "自查未挑出无据句"
        return text, stat

    # 满篇标注反而看不清重点：最多标 3 句，多出的只记账
    capped = len(flagged) > 3
    flagged = flagged[:3]

    # 逐条按句首定位
    hits_idx: List[int] = []
    common = 0
    for frag in flagged[:6]:
        f = frag.strip().strip("「」『』\"“”")
        if len(f) < 6:
            continue
        found = -1
        for k, s in enumerate(sents):
            head = _head(s)
            n = min(len(f), len(head), 40)
            if n >= 6 and head[:n] == f[:n]:
                found = k
                break
        if found < 0:
            continue
        if "据中医常识" in sents[found]:
            common += 1
            continue
        if found not in hits_idx:
            hits_idx.append(found)

    for k in hits_idx:
        i = idxs[k]
        body = parts[i].rstrip()
        tail = re.search(r"((?:\s*\[\d+\])+)\s*$", body)   # 标注放到 [n] 之后，读起来顺
        if tail:
            parts[i] = body[: tail.end()] + "〔未核〕"
        else:
            parts[i] = body + "〔未核〕"

    hit = len(hits_idx)
    tail_note = "（满篇标注反而看不清重点，最多标 3 句）" if capped else ""
    stat["flagged"] = len(flagged)
    stat["marked"] = hit
    stat["flagged_common"] = common
    stat["ok"] = False
    if hit:
        stat["note"] = f"自查：{hit} 句原文未直接支持，已就地标〔未核〕{tail_note}"
    elif common:
        stat["note"] = f"自查：模型指认 {common} 句，均属「（据中医常识）」补充，未重复标注"
    else:
        stat["note"] = f"自查：模型指认 {len(flagged)} 句，但句子已被改写、未能定位"

    bits = [f"共 {len(sents)} 句", f"{stat['cited']} 句有原文依据"]
    if int(stat["common_sense"]):
        bits.append(f"{stat['common_sense']} 句为常识补充")
    if hit:
        bits.append(f"{hit} 句原文未直接支持，已标〔未核〕")
    missing = len(flagged) - hit - common
    if not hit and missing:
        bits.append(f"{missing} 句被指为无据但已改写、未能定位")
    if not flagged:
        bits.append("未发现无据句")
    return "".join(parts) + "\n\n—— 自查：" + "，".join(bits) + "。", stat


def mode_label(mode: str) -> str:
    """给前端显示用的中文档位名。"""
    return _MODE_CFG.get(str(mode or "").strip().lower(), _MODE_CFG["standard"])["label"]


def _fast_extract(hits: List[Tuple[object, float]]) -> str:
    """快速模式：只摘原文，不解释、不编造。"""
    lines = ["以下是古籍中与该问题相关的原文（快速模式：只摘录，不做解释）："]
    for i, (ps, _) in enumerate(hits[:CONFIG.rag.max_citations], start=1):
        label = ps.cite_label() if hasattr(ps, "cite_label") else getattr(ps, "page_id", "")
        lines.append(f"[{i}] {label}：{_flat(getattr(ps, 'text', ''))}")
    return "\n".join(lines)


def _extractive_fallback(hits: List[Tuple[object, float]]) -> str:
    """模型不可用时的降级答案：只列原文，不编造。"""
    lines = ["以下是古籍中与该问题相关的原文："]
    for i, (ps, _) in enumerate(hits[:CONFIG.rag.max_citations], start=1):
        label = ps.cite_label() if hasattr(ps, "cite_label") else getattr(ps, "page_id", "")
        lines.append(f"[{i}] {label}：{_flat(getattr(ps, 'text', ''))}")
    lines.append("（大模型当前不可用，以上仅为原文摘录，未做解释。）")
    return "\n".join(lines)


def _norm_refusal(query: str, is_demo: bool, reason: str, trace: List[str], *,
                  search_query: str = "", allow_web: bool = True,
                  extra_retrieval: Optional[Dict[str, object]] = None) -> Answer:
    ret: Dict[str, object] = {
        "mode": "semantic-rag",
        "refused": True,
        "reason": reason,
        "grounding_status": "none",
        "evidence_status": "insufficient",
        "allow_web_supplement": bool(allow_web),
    }
    if search_query:
        ret["search_query"] = search_query
    if extra_retrieval:
        ret.update(extra_retrieval)
    return Answer(
        text=wrap(reason, "refusal"), evidences=[], refused=True, refuse_reason=reason,
        disclaimer=DISCLAIMER, trace=trace, backend="rag", is_demo=is_demo,
        sources=[], retrieval=ret,
    )


# ------------------------------------------------------------------
# 主入口
# ------------------------------------------------------------------

def rag_answer(query: str, *, history: Optional[List[dict]] = None,
               page_id: Optional[str] = None, scope: str = "library",
               is_demo: Optional[bool] = None, mode: str = "standard",
               allowed_page_ids=None, snapshot_blocks=None, page_labels=None,
               blocks: Optional[List[Block]] = None,
               graph_evidences: Optional[List[Evidence]] = None, original_question: str = "",
               language: translation.QaLanguage | None = None, exact_search: bool = False) -> Answer:
    """RAG 问答主入口。mode 取 fast / standard / expert，任何异常都返回合规的降级 Answer，不抛。"""
    q = (query or "").strip()
    trace: List[str] = []
    mode = str(mode or "standard").strip().lower()
    if mode not in _MODE_CFG:
        mode = "standard"
    cfg = _MODE_CFG[mode]
    trace.append(f"回答模式：{cfg['label']}（{mode}）")
    if is_demo is None:
        is_demo = bool(CONFIG.demo_mode)

    # ① 输出边界：个人诊疗 / 剂量 / 疗效类，一律拒答（不进入检索，也不交给模型，也不允许联网）
    if q and is_out_of_scope(q):
        trace.append("命中越界规则（个人诊疗 / 疗效 / 用药剂量）→ 拒答")
        return _norm_refusal(q, is_demo, out_of_scope_note(), trace, allow_web=False)

    try:
        # ② 语义检索 + 结构化方剂卡 / 多行段落混合检索
        search_question = q if exact_search else _search_question(q, history)
        kwargs = {}
        if allowed_page_ids is not None:
            kwargs.update(allowed_page_ids=allowed_page_ids, snapshot_blocks=snapshot_blocks)
        hits, meta = retrieve(search_question, top_k=cfg["top_k"], relative_keep=cfg.get("relative_keep"),
                              page_id=page_id, scope=scope, **kwargs)
        trace.append(
            f"语义检索：知识库 {meta.get('index', {}).get('vectors', 0)} 段向量，"
            f"候选 {meta.get('candidates', 0)}，命中 {meta.get('hits', 0)}，"
            f"最高相似度 {float(meta.get('top_score') or 0):.2f}，"
            f"阈值 {float(meta.get('floor') or CONFIG.rag.min_score):.2f}"
        )
        if meta.get("note"):
            trace.append(str(meta["note"]))

        method = "vector"
        target_k = int(cfg["top_k"] or CONFIG.rag.top_k)
        if not hits and blocks:
            local_hits, local_method, local_notes = corpus_search.search_local_passages(
                search_question,
                blocks=blocks,
                graph_evidences=graph_evidences or [],
                allowed_page_ids=set(allowed_page_ids) if allowed_page_ids is not None else None,
                snapshot_blocks=snapshot_blocks,
                top_k=target_k,
                is_demo=is_demo,
            )
            if local_hits:
                hits, method = local_hits, local_method
                trace.extend(local_notes or [f"{local_method}补检：命中 {len(hits)} 条可回到原文的证据"])
            else:
                hits, method = _fallback_passages(search_question, blocks, graph_evidences or [],
                                                  target_k, is_demo)
                if hits:
                    label = "图谱" if method == "graph" else "关键词"
                    trace.append(f"{label}补检：命中 {len(hits)} 条可回到原文的证据")
        elif hits and blocks and len(hits) < target_k:
            # 语义命中但条数偏少时，补充高置信结构化方剂卡避免遗漏完整方剂组成
            extra_hits, _, extra_notes = corpus_search.search_local_passages(
                search_question,
                blocks=blocks,
                graph_evidences=graph_evidences or [],
                allowed_page_ids=set(allowed_page_ids) if allowed_page_ids is not None else None,
                snapshot_blocks=snapshot_blocks,
                top_k=max(2, target_k - len(hits)),
                is_demo=is_demo,
            )
            seen_pages = {(getattr(ps, "page_id", ""), getattr(ps, "text", "")[:40]) for ps, _ in hits}
            added = 0
            for ps, sc in extra_hits:
                if getattr(ps, "source_kind", "") not in {"formula", "graph"}:
                    continue
                k_seen = (getattr(ps, "page_id", ""), getattr(ps, "text", "")[:40])
                if k_seen not in seen_pages:
                    seen_pages.add(k_seen)
                    hits.append((ps, sc))
                    added += 1
            if added:
                method = "hybrid"
                trace.extend(extra_notes)
                trace.append(f"多路融合：补充 {added} 条结构化方剂/图谱证据")
        if page_labels is not None:
            hits = [(replace(ps, book=page_labels[ps.page_id][0],
                             page_no=page_labels[ps.page_id][1]), score)
                    for ps, score in hits if ps.page_id in page_labels]
        meta.update({"retrieval_method": method if hits else "none",
                     "has_evidence": bool(hits), "hits": len(hits), "search_query": search_question})

        # ③ 无证据：严格拒答（仅当显式开启 answer_without_evidence 时才允许旧常识分支）
        if not hits:
            allow_web = corpus_search.should_allow_web_supplement(q, "rag", scope)
            if allowed_page_ids is not None:
                return _norm_refusal(q, is_demo, "当前限定范围内未检索到相关原文依据，已拒答。", trace +
                                     ["限定范围内无证据，转同范围兜底"], search_query=search_question,
                                     allow_web=allow_web)
            if not cfg["llm"]:                    # 快速模式不调模型，也不做常识补充
                return _norm_refusal(q, is_demo, "快速模式只做原文检索，本次未检索到依据",
                                     trace + ["未调用模型，因此不作常识补充"], search_query=search_question,
                                     allow_web=allow_web)
            if scope == "page":
                return _norm_refusal(q, is_demo, "当前页未检索到足够的原文依据。可以换用原文里的关键词，或扩大到全书 / 全库检索。", trace,
                                     search_query=search_question, allow_web=allow_web)
            if not CONFIG.rag.answer_without_evidence:
                summary = corpus_search.corpus_summary() if scope == "library" else {}
                hint = (f"（当前已识别古籍库共收录 {summary.get('pages', 0)} 页、"
                        f"{summary.get('formulas', 0)} 首结构化方剂）") if summary.get("pages") else ""
                reason = f"当前已识别古籍库中未检索到与该问题直接相关的原文依据，已拒答。{hint}"
                return _norm_refusal(q, is_demo, reason, trace +
                                     ["本库无直接依据，按严格闭卷约定拒答"], search_query=search_question,
                                     allow_web=allow_web,
                                     extra_retrieval={"library_summary": summary} if summary else None)
            if re.search(r"《.+?》|原文|哪(?:一)?[页卷]|出处|第\s*\d+\s*[页卷]", q):
                return _norm_refusal(q, is_demo, "古籍库未检索到能核对这项记载的原文。可以补充书名、方名或一小段原句。", trace,
                                     search_query=search_question, allow_web=allow_web)
            text = llm_client.chat_messages(
                prompt_mod.build_open_messages(q, history),
                temperature=0.3, max_tokens=700)
            if not text:
                return _norm_refusal(q, is_demo,
                                     "大模型不可用，且古籍库未检索到依据", trace +
                                     ["无证据 + 模型不可用 → 拒答"], search_query=search_question,
                                     allow_web=allow_web)
            text = _CITE_RE.sub("", text).strip()
            lead = "本古籍库未检索到直接依据。"
            if not text.startswith(lead):
                text = lead + "\n\n" + text
            trace.append("无原文依据：已按「通用中医常识」模式作答并显式声明")
            return Answer(
                text=wrap(text, "generated_open"), evidences=[], refused=False, refuse_reason="",
                disclaimer=DISCLAIMER, trace=trace, backend="rag-open", is_demo=is_demo,
                sources=[],
                retrieval={**meta, "answered_without_evidence": True, "grounding_status": "none",
                           "evidence_status": "insufficient", "allow_web_supplement": allow_web},
            )

        # ④ 有证据：按档位作答（快速只摘录 / 标准综合 / 专家分条对照）
        if not cfg["llm"]:
            text = _fast_extract(hits)
            trace.append("快速模式：只摘原文，未调用模型")
            backend = "rag-fast"
        else:
            text = llm_client.chat_messages(
                prompt_mod.build_messages(q, hits, history,
                                          style="expert" if mode == "expert" else "standard",
                                          original_question=original_question, language=language),
                temperature=0.1 if mode == "expert" else 0.2,
                max_tokens=1200 if mode == "expert" else 900)
            if not text:
                text = _extractive_fallback(hits)
                trace.append("大模型不可用：降级为原文摘录（不编造解释）")
                backend = "rag-extractive"
            else:
                model_kind = "云端大模型" if (CONFIG.llm.backend or "").lower() == "cloud" else "本机大模型"
                trace.append(f"{model_kind}已生成答案（{CONFIG.llm.model}·{cfg['label']}模式）")
                backend = "rag"

        insufficient = prompt_mod.INSUFFICIENT_EVIDENCE_MARK in text
        partial = prompt_mod.PARTIAL_EVIDENCE_MARK in text
        cleaned_raw = (
            text.replace(prompt_mod.INSUFFICIENT_EVIDENCE_MARK, "")
                .replace(prompt_mod.PARTIAL_EVIDENCE_MARK, "")
                .strip()
        )
        text = _clean_citations(cleaned_raw, len(hits))
        if not text:
            text = _clean_citations(_extractive_fallback(hits), len(hits))
            backend = "rag-extractive"
        cited = _cited_indexes(text, len(hits))
        trace.append(f"答案引用编号：{cited or '未显式标注'}")

        # 专家模式：答完再自查一遍，把原文不支持的句子挑出来（多一次模型调用）
        check: Dict[str, object] = {}
        if mode == "expert" and EXPERT_CHECK and backend == "rag":
            text, check = _self_check(q, hits, text)
            trace.append("专家自查：" + str(check.get("note") or ""))

        # 程序侧轻量方药实体引用核验（不增调 LLM，防隐性脑补）
        citation_check: Dict[str, object] = {}
        if backend == "rag" and not language:
            citation_check = corpus_search.verify_answer_citations(text, q, hits)
            if citation_check.get("note"):
                trace.append(str(citation_check["note"]))

        # ⑤ 出处：被引用的排前面，其余作为「备选出处」一并返回
        ordered = [i for i in cited] + [i for i in range(1, len(hits) + 1) if i not in cited]
        sources: List[Dict[str, object]] = []
        evidences: List[Evidence] = []
        cap = int(cfg["max_citations"] or CONFIG.rag.max_citations)
        for i in ordered[:max(1, cap)]:
            ps, score = hits[i - 1]
            sources.append(_passage_payload(ps, score, i, cited and i in cited, query=search_question))
            ev = _evidence_of(ps, score, is_demo, query=search_question)
            if ev is not None and _verify(ev, [ps]):
                if method != "vector":
                    ev.channel = "graph" if method == "graph" else (
                        "formula" if method == "formula" else "sparse"
                    )
                evidences.append(ev)

        trace.append(f"出处回映射：{len(sources)} 条（其中 {len(cited)} 条被答案显式引用）")
        trace.append("输出边界：已附免责声明；不给诊断 / 剂量 / 疗效承诺")

        if insufficient or partial or (backend == "rag" and not cited):
            grounding_status = "related"
            evidence_status = "partial"
        else:
            grounding_status = "cited"
            evidence_status = "sufficient"

        allow_web = corpus_search.should_allow_web_supplement(q, backend, scope)
        localized = language and backend == "rag" and translation.is_localized(text, language)
        return Answer(
            text=(text + "\n\n" + language.disclaimer if localized
                  else wrap(text, "generated" if backend == "rag" else "extractive")),
            evidences=evidences, refused=False, refuse_reason="",
            disclaimer=DISCLAIMER, trace=trace, backend=backend, is_demo=is_demo,
            sources=sources,
            retrieval={**meta, "cited": cited, "answered_without_evidence": False,
                       "qa_mode": mode, "qa_mode_label": cfg["label"],
                       "grounding_status": grounding_status,
                       "evidence_status": evidence_status,
                       "allow_web_supplement": allow_web,
                       **({"citation_check": citation_check} if citation_check else {}),
                       **({"self_check": check} if check else {})},
        )
    except Exception as exc:
        logger.warning("RAG 链路异常：%s", exc)
        return _norm_refusal(q, is_demo, "问答链路异常，未能给出可靠答案",
                             trace + [f"异常：{type(exc).__name__}"], allow_web=False)


def rag_status() -> dict:
    """知识库与索引状态，供 /api/rag/status 与前端徽标使用。"""
    idx = get_index()
    stats = kb.library_stats()
    summary = corpus_search.corpus_summary()
    return {
        "enabled": bool(CONFIG.rag.enabled),
        "embed": {"backend": CONFIG.embed.backend, "model": CONFIG.embed.model,
                  "enabled": CONFIG.embed.enabled},
        "llm": {"backend": CONFIG.llm.backend, "model": CONFIG.llm.model,
                "enabled": CONFIG.llm.enabled},
        "web_search": {
            "enabled": bool(CONFIG.web_search.enabled),
            "provider": CONFIG.web_search.provider,
        },
        "library": {**stats, "formulas": summary.get("formulas", 0),
                    "formula_entries": summary.get("formula_entries", 0)},
        "index": idx.status(),
        "params": {"top_k": CONFIG.rag.top_k, "min_score": CONFIG.rag.min_score,
                   "relative_keep": CONFIG.rag.relative_keep,
                   "answer_without_evidence": CONFIG.rag.answer_without_evidence},
    }
