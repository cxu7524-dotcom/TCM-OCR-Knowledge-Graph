# -*- coding: utf-8 -*-
"""
qa/corpus_search.py —— 本库全量可溯源检索（OCR 段落 + 方剂卡 + 图谱 + 确定性计算 + 引用核验）

职责：
  1. 统一纳管当前已识别的所有本库资产：OCR 原文块（含校勘后最新文本）、
     结构化方剂卡（formula_extractions）、实体关系与书籍目录元数据；
  2. 对数量统计、书目盘点、按药材反查方剂等确定性问题直接由数据库计算，
     不交给大模型估算，同时附上精确书/页/行出处；
  3. 即使本地向量模型未就绪，也能通过「方剂卡通道 + 多行语义段落词频加权通道 + 图谱通道」
     完成高精度可溯源召回，并自动填充真实书名、book_id 与 page_no；
  4. 生成后执行轻量程序侧引用核验，排查回答中新引入但未见于所引原文的方药术语。
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from app import store
from app.schemas import Answer, Block, Evidence, norm_for_match
from extract.schema import FORMULAS, HERBS

from .disclaimer import DISCLAIMER, wrap
from .kb import Passage, book_of
from .retrieve import core_terms, term_score

# 常用古今词等价映射（复用于结构化与段落召回）
CLASSICAL_SYNONYMS: Dict[str, List[str]] = {
    "失眠": ["不寐", "不得眠", "目不瞑"],
    "睡眠": ["寐", "卧"],
    "腹泻": ["泄泻", "下利", "下痢", "溏泄", "自利"],
    "拉肚": ["泄泻", "下利", "自利"],
    "便秘": ["大便不通", "燥结", "不便"],
    "咳嗽": ["咳逆", "嗽", "咳"],
    "气喘": ["喘", "哮"],
    "发热": ["身热", "壮热", "潮热", "发热"],
    "发烧": ["身热", "壮热", "发热"],
    "头痛": ["头风", "头疼"],
    "头晕": ["眩", "眩晕", "冒"],
    "心悸": ["惊悸", "怔忡", "心动悸"],
    "呕吐": ["呕", "吐", "哕"],
    "水肿": ["浮肿", "水气", "肿满"],
    "中风": ["中风", "卒中", "偏枯"],
    "风湿": ["痹", "历节"],
    "关节痛": ["痹", "历节"],
    "月经": ["经水", "月水", "天癸"],
    "怀孕": ["妊娠", "胎", "妊"],
    "孕妇": ["妊娠", "胎前", "妊妇"],
    "产后": ["产后", "蓐"],
    "胃痛": ["胃脘痛", "心痛", "胃气"],
    "肚子疼": ["腹痛", "腹中痛"],
    "出血": ["血证", "吐血", "衄血", "下血"],
    "疮": ["疮疡", "痈", "疖", "疽"],
    "上火": ["火热", "火证", "热证"],
    "痰": ["痰饮", "痰"],
    "抑郁": ["郁证", "郁"],
    "糖尿病": ["消渴", "三消"],
    "高血压": ["眩晕", "肝阳", "上亢"],
}

_HERB_SORTED = sorted({h for h in HERBS if len(h) >= 2}, key=lambda s: (-len(s), s))
_FORMULA_SORTED = sorted({f for f in FORMULAS if len(f) >= 2}, key=lambda s: (-len(s), s))
_ENTITY_TERMS = sorted(set(_HERB_SORTED) | set(_FORMULA_SORTED), key=lambda s: (-len(s), s))

_BAD_PERSONAL = ("我", "你", "您")


@dataclass
class PageInfo:
    page_id: str
    book_id: str = ""
    book_title: str = ""
    page_no: Optional[int] = None
    is_demo: bool = False


@dataclass
class FormulaCardItem:
    page_id: str
    book_id: str
    book_title: str
    page_no: Optional[int]
    name: str
    name_norm: str
    composition: str
    context: str
    herbs: List[str] = field(default_factory=list)
    blocks: List[Block] = field(default_factory=list)


def expand_terms(query: str) -> Tuple[List[str], List[str]]:
    """提取检索核心词 + 命中的古籍等价词。"""
    q = str(query or "").strip()
    q_norm = norm_for_match(q)
    terms = [t for t in core_terms(q_norm) if t]
    extras: List[str] = []
    for modern, classics in CLASSICAL_SYNONYMS.items():
        if modern in q or modern in q_norm:
            for c in classics:
                cn = norm_for_match(c)
                if cn and cn not in extras and cn not in terms:
                    extras.append(cn)
    return terms, extras


def load_page_catalog(allowed_page_ids: Optional[Set[str]] = None,
                      include_demo: bool = False) -> Dict[str, PageInfo]:
    """读取页面目录与真实书名映射。"""
    catalog: Dict[str, PageInfo] = {}
    try:
        store.init_db()
        conn = store.connect()
        try:
            book_map = {
                str(r[0]): str(r[1] or "").strip()
                for r in conn.execute("SELECT book_id, title FROM books").fetchall()
                if r and r[0]
            }
            rows = conn.execute(
                "SELECT page_id, book_id, page_no, is_demo FROM pages"
            ).fetchall()
        finally:
            conn.close()
        for pid, raw_bid, page_no, is_demo in rows:
            page_id = str(pid or "")
            if not page_id:
                continue
            demo = bool(is_demo)
            if not include_demo and demo and allowed_page_ids is None:
                continue
            if allowed_page_ids is not None and page_id not in allowed_page_ids:
                continue
            bid = str(raw_bid or "").strip()
            real_bid = "" if bid in ("", "__unassigned__") else bid
            title = book_map.get(real_bid) or book_of(page_id)
            pno = page_no if isinstance(page_no, int) and page_no > 0 else None
            catalog[page_id] = PageInfo(
                page_id=page_id, book_id=real_bid, book_title=title,
                page_no=pno, is_demo=demo,
            )
    except Exception:
        return {}
    return catalog


def _extract_source_refs(obj: object) -> List[Tuple[str, str]]:
    """从方剂卡字段的 source 结构中提取 (block_ref, line_id) 列表。"""
    refs: List[Tuple[str, str]] = []
    if not isinstance(obj, dict):
        return refs
    src = obj.get("source") if "source" in obj else obj
    if isinstance(src, dict):
        items = src.get("sources")
        if isinstance(items, list):
            for it in items:
                if isinstance(it, dict):
                    bref = str(it.get("block_ref") or "").strip()
                    lid = str(it.get("line_id") or "").strip()
                    if bref or lid:
                        refs.append((bref, lid))
    return refs


def _resolve_formula_blocks(page_id: str, formula: dict, page_blocks: List[Block]) -> List[Block]:
    by_ref = {b.block_ref: b for b in page_blocks if b.block_ref}
    by_line = {b.line_id: b for b in page_blocks if b.line_id}
    refs: List[Tuple[str, str]] = []
    for key in ("name_field", "name", "context", "composition"):
        refs.extend(_extract_source_refs(formula.get(key)))
    for row in formula.get("rows") or []:
        if isinstance(row, dict):
            for rk in ("herb", "dose", "processing", "qualifier_field"):
                refs.extend(_extract_source_refs(row.get(rk)))
    matched: List[Block] = []
    seen = set()
    for bref, lid in refs:
        b = by_ref.get(bref) if bref else None
        if b is None and lid:
            b = by_line.get(lid)
        if b is not None:
            key = (b.page_id, b.line_id, b.source_hash)
            if key not in seen:
                seen.add(key)
                matched.append(b)
    matched.sort(key=lambda b: (getattr(b, "reading_order", 0) or 0, b.line_id))
    return matched


def load_formula_cards(allowed_page_ids: Optional[Set[str]] = None,
                       blocks_by_page: Optional[Dict[str, List[Block]]] = None,
                       catalog: Optional[Dict[str, PageInfo]] = None,
                       include_demo: bool = False) -> List[FormulaCardItem]:
    """从 SQLite 的 formula_extractions 加载并锚定方剂卡到真实 OCR 块。"""
    cat = catalog if catalog is not None else load_page_catalog(allowed_page_ids, include_demo=include_demo)
    if not cat:
        return []
    cards: List[FormulaCardItem] = []
    try:
        store.init_db()
        conn = store.connect()
        try:
            rows = conn.execute("SELECT page_id, payload FROM formula_extractions").fetchall()
        finally:
            conn.close()
    except Exception:
        return []

    block_cache: Dict[str, List[Block]] = dict(blocks_by_page or {})
    for pid, raw_payload in rows:
        page_id = str(pid or "")
        if page_id not in cat:
            continue
        info = cat[page_id]
        try:
            data = json.loads(raw_payload) if isinstance(raw_payload, str) else {}
        except Exception:
            continue
        formulas = data.get("formulas") or []
        if not isinstance(formulas, list) or not formulas:
            continue
        pblocks = block_cache.get(page_id)
        if pblocks is None:
            try:
                pblocks = store.get_blocks(page_id) or []
            except Exception:
                pblocks = []
            block_cache[page_id] = pblocks
        if not pblocks:
            continue

        for f in formulas:
            if not isinstance(f, dict):
                continue
            nf = f.get("name_field") if isinstance(f.get("name_field"), dict) else {}
            nm = f.get("name") if isinstance(f.get("name"), dict) else {}
            name = str(nf.get("value") or nm.get("text") or "").strip()
            name_norm = norm_for_match(nm.get("text_norm") or name)
            comp_obj = f.get("composition") if isinstance(f.get("composition"), dict) else {}
            ctx_obj = f.get("context") if isinstance(f.get("context"), dict) else {}
            composition = str(comp_obj.get("text") or "").strip()
            context = str(ctx_obj.get("text") or "").strip()
            herbs: List[str] = []
            for row in f.get("rows") or []:
                if not isinstance(row, dict):
                    continue
                h_obj = row.get("herb") if isinstance(row.get("herb"), dict) else {}
                hv = str(h_obj.get("value") or "").strip()
                if hv and hv not in {"待核", "未知", "缺失"} and hv not in herbs:
                    herbs.append(hv)
            src_blocks = _resolve_formula_blocks(page_id, f, pblocks)
            if not src_blocks:
                continue
            if not context:
                context = "".join((b.text or "").strip() for b in src_blocks)
            if not name and not context:
                continue
            cards.append(FormulaCardItem(
                page_id=page_id,
                book_id=info.book_id,
                book_title=info.book_title,
                page_no=info.page_no,
                name=name or "无名方",
                name_norm=name_norm,
                composition=composition,
                context=context,
                herbs=herbs,
                blocks=src_blocks,
            ))
    return cards


def corpus_summary(allowed_page_ids: Optional[Set[str]] = None,
                   include_demo: bool = False) -> Dict[str, object]:
    """统计当前检索范围内已识别的书籍、页数与方剂数，供拒答说明与前端显示。"""
    cat = load_page_catalog(allowed_page_ids, include_demo=include_demo)
    books: Dict[str, int] = {}
    for info in cat.values():
        key = info.book_title or "未归类页面"
        books[key] = books.get(key, 0) + 1
    cards = load_formula_cards(allowed_page_ids, catalog=cat, include_demo=include_demo)
    unique_formulas = {c.name_norm for c in cards if c.name_norm and c.name != "无名方"}
    return {
        "pages": len(cat),
        "books": len(books),
        "book_titles": sorted(books.keys())[:12],
        "formulas": len(unique_formulas),
        "formula_entries": len(cards),
    }


def _card_to_passage(card: FormulaCardItem, idx: int) -> Passage:
    quote = card.context or "".join((b.text or "").strip() for b in card.blocks)
    embed_parts = [card.name, " ".join(card.herbs), card.composition, quote]
    embed_text = norm_for_match(" ".join(p for p in embed_parts if p))
    return Passage(
        pid=f"{card.page_id}#f{idx:03d}",
        page_id=card.page_id,
        book=card.book_title,
        text=quote,
        embed_text=embed_text,
        blocks=list(card.blocks),
        page_no=card.page_no,
        book_id=card.book_id,
        source_kind="formula",
    )


def _passage_to_source(ps: Passage, index: int, score: float, cited: bool = True) -> Dict[str, object]:
    blocks = list(ps.blocks or [])
    first = blocks[0] if blocks else None
    last = blocks[-1] if blocks else None
    line_span = ""
    if first is not None:
        line_span = first.line_id if (last is None or last.line_id == first.line_id) \
            else f"{first.line_id}–{last.line_id}"
    label = ps.cite_label()
    return {
        "index": index,
        "book": ps.book,
        "book_id": ps.book_id,
        "page_no": ps.page_no,
        "label": label,
        "page_id": ps.page_id,
        "line_id": getattr(first, "line_id", ""),
        "line_span": line_span,
        "quote": re.sub(r"\s*\n\s*", " ", ps.text or "").strip(),
        "bbox": list(getattr(first, "bbox", []) or []),
        "source_hash": getattr(first, "source_hash", ""),
        "score": round(float(score), 4),
        "cited": cited,
        "blocks": len(blocks),
        "source_kind": ps.source_kind,
    }


def _best_matching_block(ps: object, query: str) -> Optional[Block]:
    """在多行段落里挑出最直接命中查询词的原文块，用于精准原图 bbox 定位。"""
    blocks = [b for b in (getattr(ps, "blocks", []) or []) if getattr(b, "text", "")]
    if not blocks:
        return None
    if len(blocks) == 1 or not query:
        return blocks[0]
    terms, extras = expand_terms(query)
    best_b = blocks[0]
    best_sc = -1.0
    for b in blocks:
        hay = norm_for_match(b.text_norm or b.text)
        sc = sum(term_score(hay, t) for t in terms)
        for e in extras:
            if len(e) >= 2 and e in hay:
                sc += 35.0
        if sc > best_sc:
            best_sc = sc
            best_b = b
    return best_b if best_sc > 0 else blocks[0]


def _passage_to_evidence(ps: Passage, score: float, channel: str, is_demo: bool) -> Optional[Evidence]:
    blocks = [b for b in (ps.blocks or []) if getattr(b, "text", "")]
    if not blocks:
        return None
    b = blocks[0]
    return Evidence(
        page_id=b.page_id,
        bbox=list(b.bbox),
        line_id=b.line_id,
        quote=b.text,
        source_hash=b.source_hash,
        score=round(float(score), 4),
        block_ref=b.block_ref or "",
        channel=channel,
        role="relation",
        is_demo=is_demo,
    )


def try_deterministic_answer(query: str, *, scope: str = "library",
                             allowed_page_ids: Optional[Set[str]] = None,
                             blocks_by_page: Optional[Dict[str, List[Block]]] = None,
                             is_demo: bool = False) -> Optional[Answer]:
    """对统计/盘点/按药材反查方剂等确定性问题直接查库计算并附原文出处。"""
    q = re.sub(r"\s+", "", str(query or "")).strip("？?！!。，,；;：:")
    if not q or any(p in q for p in _BAD_PERSONAL):
        return None

    q_norm = norm_for_match(q)
    include_demo = bool(is_demo) or (allowed_page_ids is not None)
    cat = load_page_catalog(allowed_page_ids, include_demo=include_demo)
    if not cat:
        return None

    scope_word = "本页" if scope == "page" else ("本书" if scope == "book" else "当前已识别古籍库")

    # 1) 书目 / 页面规模盘点
    if re.search(r"(?:识别|入库|收录|有)(?:了)?(?:哪些|什么|几本|多少本|几页|多少页)(?:古籍|医书|书|书籍|页面|页)", q_norm):
        books: Dict[str, int] = {}
        for info in cat.values():
            name = info.book_title or "未归类页面"
            books[name] = books.get(name, 0) + 1
        cards = load_formula_cards(allowed_page_ids, blocks_by_page=blocks_by_page,
                                   catalog=cat, include_demo=include_demo)
        uniq_f = {c.name_norm for c in cards if c.name_norm and c.name != "无名方"}
        lines = [
            f"{scope_word}目前共收录 {len(books)} 部来源/书籍、{len(cat)} 页古籍，已结构化识别有名方剂 {len(uniq_f)} 首（共 {len(cards)} 条方剂记录）："
        ]
        for title, cnt in sorted(books.items(), key=lambda kv: (-kv[1], kv[0]))[:12]:
            lines.append(f"· 《{title}》：{cnt} 页")
        if len(books) > 12:
            lines.append(f"……其余 {len(books) - 12} 项未逐一列出。")
        return Answer(
            text=wrap("\n".join(lines), "extractive"),
            evidences=[],
            refused=False,
            refuse_reason="",
            disclaimer=DISCLAIMER,
            trace=[f"确定性数据库统计：{len(books)} 部书 / {len(cat)} 页 / {len(uniq_f)} 首方剂"],
            backend="structured",
            is_demo=is_demo,
            sources=[],
            retrieval={
                "mode": "structured-query",
                "retrieval_method": "structured",
                "scope": scope,
                "hits": len(cat),
                "has_evidence": True,
                "grounding_status": "cited",
                "evidence_status": "sufficient",
                "allow_web_supplement": False,
                "deterministic": True,
            },
        )

    # 2) 方剂数量 / 清单统计
    if re.search(r"(?:一共|总共|共)?(?:识别|提取|收录|包含|有)(?:了)?(?:多少|几)(?:个|首|条)?(?:方剂|方子|药方|汤方)", q_norm) \
            or re.fullmatch(r"(?:当前|全库|本书|本页|这里|知识库里?)?(?:识别了|收录了|包含|有)?(?:哪些|什么)(?:方剂|方子|药方)", q_norm):
        cards = load_formula_cards(allowed_page_ids, blocks_by_page=blocks_by_page,
                                   catalog=cat, include_demo=include_demo)
        named = [c for c in cards if c.name and c.name != "无名方"]
        if not named:
            reason = f"{scope_word}当前尚未识别出结构化有名方剂记录。"
            return Answer(
                text=wrap(reason, "refusal"),
                evidences=[], refused=True, refuse_reason=reason, disclaimer=DISCLAIMER,
                trace=["确定性方剂统计：当前范围无已识别有名方剂 → 拒答"],
                backend="structured", is_demo=is_demo, sources=[],
                retrieval={
                    "mode": "structured-query", "retrieval_method": "structured",
                    "scope": scope, "hits": 0, "has_evidence": False,
                    "grounding_status": "none", "evidence_status": "insufficient",
                    "allow_web_supplement": False, "deterministic": True,
                },
            )
        dedup: Dict[str, FormulaCardItem] = {}
        for c in named:
            key = c.name_norm or c.name
            if key not in dedup:
                dedup[key] = c
        sample = list(dedup.values())[:8]
        sources: List[Dict[str, object]] = []
        evidences: List[Evidence] = []
        bullets: List[str] = []
        for idx, card in enumerate(sample, start=1):
            ps = _card_to_passage(card, idx)
            sources.append(_passage_to_source(ps, idx, 100.0, cited=True))
            ev = _passage_to_evidence(ps, 100.0, "structured", is_demo)
            if ev is not None:
                evidences.append(ev)
            herb_note = f"（含 {'、'.join(card.herbs[:5])}{'等' if len(card.herbs) > 5 else ''}）" if card.herbs else ""
            bullets.append(f"· {card.name}{herb_note} [{idx}]")
        head = f"{scope_word}共结构化识别出 {len(dedup)} 首去重有名方剂（合计 {len(named)} 条记录），部分代表方剂如下："
        if len(dedup) > len(sample):
            bullets.append(f"……其余 {len(dedup) - len(sample)} 首方剂可在知识库/图谱页查看完整清单。")
        return Answer(
            text=wrap("\n".join([head] + bullets), "extractive"),
            evidences=evidences, refused=False, refuse_reason="", disclaimer=DISCLAIMER,
            trace=[f"确定性方剂统计：去重有名方剂 {len(dedup)} 首，附 {len(sources)} 条原文出处"],
            backend="structured", is_demo=is_demo, sources=sources,
            retrieval={
                "mode": "structured-query", "retrieval_method": "structured",
                "scope": scope, "hits": len(dedup), "has_evidence": True,
                "cited": list(range(1, len(sources) + 1)),
                "grounding_status": "cited", "evidence_status": "sufficient",
                "allow_web_supplement": False, "deterministic": True,
            },
        )

    # 3) 按药材反查方剂：如「哪些方剂含有甘草」「含人参的方子有哪些」
    m_herb = re.search(
        r"(?:哪些|什么|哪几首|有哪几?首?)(?:方剂|方子|药方|汤方)?(?:中|里)?(?:含有|含|用到|包含|配伍了|用了|有)(?P<h1>[\u4e00-\u9fa5]{2,8})"
        r"|(?:含有|包含|用到|含)(?P<h2>[\u4e00-\u9fa5]{2,8})的(?:方剂|方子|药方)(?:有哪些|是什么|有几个|有多少)?",
        q_norm,
    )
    if m_herb:
        raw_herb = (m_herb.group("h1") or m_herb.group("h2") or "").strip("这味药材")
        herb_norm = norm_for_match(raw_herb)
        if herb_norm and len(herb_norm) >= 2:
            cards = load_formula_cards(allowed_page_ids, blocks_by_page=blocks_by_page,
                                       catalog=cat, include_demo=include_demo)
            matched: List[FormulaCardItem] = []
            seen_names = set()
            for c in cards:
                herbs_norm = [norm_for_match(h) for h in c.herbs]
                comp_norm = norm_for_match(c.composition)
                if any(herb_norm == hn or herb_norm in hn for hn in herbs_norm) or (herb_norm in comp_norm):
                    key = (c.name_norm or c.name, c.page_id)
                    if key not in seen_names:
                        seen_names.add(key)
                        matched.append(c)
            if not matched:
                reason = f"{scope_word}的结构化方剂记录中未查到明确含有「{raw_herb}」的方剂。"
                return Answer(
                    text=wrap(reason, "refusal"),
                    evidences=[], refused=True, refuse_reason=reason, disclaimer=DISCLAIMER,
                    trace=[f"确定性药材反查：{raw_herb} 未命中方剂卡 → 拒答"],
                    backend="structured", is_demo=is_demo, sources=[],
                    retrieval={
                        "mode": "structured-query", "retrieval_method": "structured",
                        "scope": scope, "hits": 0, "has_evidence": False,
                        "grounding_status": "none", "evidence_status": "insufficient",
                        "allow_web_supplement": True, "deterministic": True,
                    },
                )
            top_cards = matched[:8]
            sources = []
            evidences = []
            bullets = []
            for idx, card in enumerate(top_cards, start=1):
                ps = _card_to_passage(card, idx)
                sources.append(_passage_to_source(ps, idx, 100.0, cited=True))
                ev = _passage_to_evidence(ps, 100.0, "structured", is_demo)
                if ev is not None:
                    evidences.append(ev)
                comp = card.composition or ("、".join(card.herbs[:6]))
                comp_str = f"：{comp[:60]}{'…' if len(comp) > 60 else ''}" if comp else ""
                bullets.append(f"· {card.name}（{ps.cite_label()}）{comp_str} [{idx}]")
            head = f"在{scope_word}已识别的方剂中，共有 {len(matched)} 条方剂记录明确含有「{raw_herb}」："
            if len(matched) > len(top_cards):
                bullets.append(f"……其余 {len(matched) - len(top_cards)} 条可进一步按书名筛选核对。")
            return Answer(
                text=wrap("\n".join([head] + bullets), "extractive"),
                evidences=evidences, refused=False, refuse_reason="", disclaimer=DISCLAIMER,
                trace=[f"确定性药材反查：命中 {len(matched)} 条含「{raw_herb}」的方剂卡"],
                backend="structured", is_demo=is_demo, sources=sources,
                retrieval={
                    "mode": "structured-query", "retrieval_method": "structured",
                    "scope": scope, "hits": len(matched), "has_evidence": True,
                    "cited": list(range(1, len(sources) + 1)),
                    "grounding_status": "cited", "evidence_status": "sufficient",
                    "allow_web_supplement": False, "deterministic": True,
                },
            )
    return None


def _group_blocks_by_page(blocks: Sequence[Block]) -> Dict[str, List[Block]]:
    grouped: Dict[str, List[Block]] = {}
    for b in blocks:
        if isinstance(b, Block) and (b.text or "").strip():
            grouped.setdefault(b.page_id, []).append(b)
    for pid in grouped:
        grouped[pid].sort(key=lambda b: (getattr(b, "reading_order", 0) or 0, b.line_id))
    return grouped


def _build_window_passages(blocks_by_page: Dict[str, List[Block]],
                           catalog: Dict[str, PageInfo],
                           target_chars: int = 180) -> List[Passage]:
    """把每页块按阅读顺序拼成语义段落（保留完整原文块回溯锚点）。"""
    passages: List[Passage] = []
    for pid, pblocks in blocks_by_page.items():
        info = catalog.get(pid)
        book_name = info.book_title if info else book_of(pid)
        book_id = info.book_id if info else ""
        page_no = info.page_no if info else None
        cur: List[Block] = []
        cur_len = 0
        seq = 0
        for b in pblocks:
            t = (b.text or "").strip()
            if not t:
                continue
            if cur and cur_len + len(t) > target_chars and cur_len >= 60:
                text = "".join((x.text or "").strip() for x in cur)
                embed = "".join((x.text_norm or x.text or "").strip() for x in cur)
                passages.append(Passage(
                    pid=f"{pid}#w{seq:03d}", page_id=pid, book=book_name,
                    text=text, embed_text=norm_for_match(embed),
                    blocks=list(cur), page_no=page_no, book_id=book_id,
                    source_kind="ocr",
                ))
                seq += 1
                # 保留最后 1 行重叠，防止跨段把方名与主治拆开
                cur = [cur[-1]] if len(cur) > 1 else []
                cur_len = len((cur[0].text or "").strip()) if cur else 0
            cur.append(b)
            cur_len += len(t)
        if cur:
            text = "".join((x.text or "").strip() for x in cur)
            embed = "".join((x.text_norm or x.text or "").strip() for x in cur)
            passages.append(Passage(
                pid=f"{pid}#w{seq:03d}", page_id=pid, book=book_name,
                text=text, embed_text=norm_for_match(embed),
                blocks=list(cur), page_no=page_no, book_id=book_id,
                source_kind="ocr",
            ))
    return passages


def search_local_passages(query: str,
                          blocks: Optional[Sequence[Block]] = None,
                          *,
                          graph_evidences: Optional[Sequence[Evidence]] = None,
                          allowed_page_ids: Optional[Set[str]] = None,
                          snapshot_blocks: Optional[Dict[str, List[Block]]] = None,
                          top_k: int = 6,
                          is_demo: bool = False) -> Tuple[List[Tuple[Passage, float]], str, List[str]]:
    """多路融合本库检索：图谱证据 + 结构化方剂卡 + 多行语义段落 IDF 词频匹配。

    返回 (hits, primary_method, trace_notes)。
    """
    notes: List[str] = []
    q_norm = norm_for_match(query)
    if not q_norm:
        return [], "none", notes

    terms, extras = expand_terms(query)
    all_terms = terms + [e for e in extras if e not in terms]
    if not all_terms:
        return [], "none", notes

    blocks_by_page: Dict[str, List[Block]] = {}
    if snapshot_blocks is not None:
        for pid, blks in snapshot_blocks.items():
            if allowed_page_ids is None or pid in allowed_page_ids:
                blocks_by_page[pid] = sorted(
                    list(blks), key=lambda b: (getattr(b, "reading_order", 0) or 0, b.line_id)
                )
    elif blocks:
        blocks_by_page = _group_blocks_by_page(blocks)
        if allowed_page_ids is not None:
            blocks_by_page = {pid: blks for pid, blks in blocks_by_page.items() if pid in allowed_page_ids}

    page_ids = set(blocks_by_page.keys()) if blocks_by_page else allowed_page_ids
    catalog = load_page_catalog(page_ids, include_demo=is_demo or (page_ids is not None))

    scored: List[Tuple[Passage, float, str]] = []

    # 通道 A：图谱已核验关系证据（如存在）
    if graph_evidences and blocks_by_page:
        by_loc = {
            (b.page_id, b.line_id, b.source_hash): b
            for blks in blocks_by_page.values() for b in blks
        }
        seen_g = set()
        for idx, ev in enumerate(graph_evidences):
            loc = (ev.page_id, ev.line_id, ev.source_hash)
            blk = by_loc.get(loc)
            if loc in seen_g or blk is None or not ev.quote or ev.quote not in blk.text:
                continue
            seen_g.add(loc)
            info = catalog.get(blk.page_id)
            ps = Passage(
                pid=f"{blk.page_id}#g{idx:03d}",
                page_id=blk.page_id,
                book=info.book_title if info else book_of(blk.page_id),
                text=ev.quote,
                embed_text=norm_for_match(blk.text_norm or blk.text),
                blocks=[blk],
                page_no=info.page_no if info else None,
                book_id=info.book_id if info else "",
                source_kind="graph",
            )
            scored.append((ps, 180.0 + float(ev.score or 0.0), "graph"))
        if scored:
            notes.append(f"图谱关系通道命中 {len(scored)} 条")

    # 通道 B：结构化方剂卡检索（优先保留整首方剂的完整组成与主治）
    formula_hits = 0
    if catalog:
        cards = load_formula_cards(
            allowed_page_ids=set(catalog.keys()),
            blocks_by_page=blocks_by_page or None,
            catalog=catalog,
            include_demo=is_demo or (page_ids is not None),
        )
        for idx, card in enumerate(cards):
            hay_name = card.name_norm
            hay_full = norm_for_match(f"{card.name} {' '.join(card.herbs)} {card.composition} {card.context}")
            if not hay_full:
                continue
            sc = 0.0
            exact_name_hit = False
            if hay_name and len(hay_name) >= 2 and hay_name in q_norm:
                sc += 160.0 + len(hay_name) * 10.0
                exact_name_hit = True
            for t in terms:
                if len(t) < 2:
                    continue
                if hay_name and (t == hay_name or t in hay_name):
                    sc += 110.0
                    exact_name_hit = True
                elif t in hay_full:
                    sc += 48.0 + min(len(t), 6) * 4.0
                else:
                    sub = term_score(hay_full, t)
                    if sub >= 25.0:
                        sc += sub * 0.55
            for e in extras:
                if len(e) >= 2 and e in hay_full:
                    sc += 38.0
            if sc >= 42.0 or exact_name_hit:
                ps = _card_to_passage(card, idx)
                scored.append((ps, sc, "formula"))
                formula_hits += 1
        if formula_hits:
            notes.append(f"结构化方剂卡通道命中 {formula_hits} 首")

    # 通道 C：多行语义段落 IDF + 术语加权检索
    passage_hits = 0
    if blocks_by_page:
        passages = _build_window_passages(blocks_by_page, catalog)
        n_docs = max(1, len(passages))
        # 计算每个检索词的文档频次用于轻度 IDF 加权
        df: Dict[str, int] = {}
        for t in all_terms:
            if len(t) >= 2:
                df[t] = sum(1 for ps in passages if t in ps.embed_text)

        for ps in passages:
            hay = ps.embed_text
            if not hay:
                continue
            sc = 0.0
            matched_core = 0
            for t in terms:
                if len(t) < 2:
                    continue
                idf = 1.0 + math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0))
                if t in hay:
                    matched_core += 1
                    bonus = 1.35 if t in _ENTITY_TERMS else 1.0
                    sc += 45.0 * idf * bonus
                else:
                    s_part = term_score(hay, t)
                    if s_part >= 20.0:
                        sc += s_part * 0.65
            for e in extras:
                if len(e) >= 2 and e in hay:
                    matched_core += 1
                    idf = 1.0 + math.log((n_docs + 1.0) / (df.get(e, 0) + 1.0))
                    sc += 36.0 * idf
            if sc >= 24.0 and (matched_core >= 1 or sc >= 38.0):
                scored.append((ps, sc, "keyword"))
                passage_hits += 1
        if passage_hits:
            notes.append(f"原文段落词频通道命中 {passage_hits} 段")

    if not scored:
        return [], "none", notes

    scored.sort(key=lambda item: (-item[1], item[0].page_id, item[0].pid))
    best_score = scored[0][1]
    floor = max(24.0, best_score * 0.42)

    deduped: List[Tuple[Passage, float]] = []
    methods: List[str] = []
    seen_span = set()
    for ps, sc, m in scored:
        if sc < floor and len(deduped) >= 2:
            continue
        first_line = ps.blocks[0].line_id if ps.blocks else ""
        last_line = ps.blocks[-1].line_id if ps.blocks else ""
        key = (ps.page_id, first_line, last_line)
        # 避免同一页完全重复引文占满槽位
        if key in seen_span:
            continue
        seen_span.add(key)
        deduped.append((ps, round(sc, 2)))
        methods.append(m)
        if len(deduped) >= max(1, int(top_k)):
            break

    primary = "hybrid" if len(set(methods)) > 1 else (methods[0] if methods else "none")
    return deduped, primary, notes


def verify_answer_citations(answer_text: str, query: str, hits: Sequence[Tuple[object, float]]) -> Dict[str, object]:
    """轻量程序侧引用核验：检查回答中新出现的方剂/药材实体是否真实见于引文原文。"""
    ans_norm = norm_for_match(answer_text)
    q_norm = norm_for_match(query)
    if not ans_norm or not hits:
        return {"verified": True, "checked_terms": [], "unmatched_terms": [], "note": ""}

    evidence_norm = " ".join(norm_for_match(getattr(ps, "text", "")) for ps, _ in hits)
    checked: List[str] = []
    unmatched: List[str] = []
    covered_chars: Set[str] = set()

    for term in _ENTITY_TERMS:
        t_norm = norm_for_match(term)
        if len(t_norm) < 2 or t_norm not in ans_norm:
            continue
        # 跳过已被更长词覆盖的短词（例如已查“桂枝汤”就不重复查“桂枝”若只在方名中出现）
        if any(t_norm in longer and t_norm != longer for longer in checked):
            continue
        checked.append(t_norm)
        # 用户问题本身提到的词可能出现在“原文未提及 XX”里，仅当模型把未在原文出现的方药当成答案新引入事实时才预警
        if t_norm not in evidence_norm and t_norm not in q_norm:
            unmatched.append(term)
        if len(checked) >= 20:
            break

    verified = len(unmatched) == 0
    note = (
        f"程序核验：已核对 {len(checked)} 个方药术语，全部见于所引本库原文"
        if verified and checked else
        (f"程序核验提示：以下术语未直接见于所引本库原文，请核对原图：{'、'.join(unmatched[:5])}"
         if unmatched else "")
    )
    return {
        "verified": verified,
        "checked_terms": checked,
        "unmatched_terms": unmatched[:6],
        "note": note,
    }


def should_allow_web_supplement(question: str, backend: str, scope: str,
                                deterministic: bool = False) -> bool:
    """判定该问题是否适合触发外部权威古籍检索补充。"""
    if backend in {"boundary", "about", "direct-chat"} or scope == "chat":
        return False
    if deterministic:
        # 本库书目/数量统计题不需要去全网搜；按药材查方剂本库无命中时在调用处单独允许
        return False
    q_norm = norm_for_match(question)
    if re.search(r"(?:本页|当前页|刚才上传|我上传|已识别了多少|一共识别|知识库里有哪些书)", q_norm):
        return False
    return True
