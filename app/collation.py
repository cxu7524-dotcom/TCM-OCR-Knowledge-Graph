# -*- coding: utf-8 -*-
"""app/collation.py —— 人工校勘（collation）的纯逻辑层

职责边界（刻意的）：
  - 只做「文本更改集 → 修订后的 Block 列表 → 结构差异」这段纯计算；
  - 不读写数据库、不碰 HTTP、不重建索引——持久化在 app/store.py，
    路由与状态机在 app/main.py。这样规则可以单独测，不启动服务也能验证。

三条硬约束：
  1. **原文不可变**：Block.text_original 始终保留 OCR 原样，本次只改 Block.text；
  2. **不捏造结构**：由入库共用的抽取流程重新生成结构，
     校勘不会让「勾选已确认」凭空生成实体或关系；
  3. **证据随文**：改过的块重算 source_hash（内容变了指纹就得变），
     bbox / line_id / block_ref 等定位信息一律不动，保证还能回原图。

数据流：
  原文块 + 更改集
    → apply_changes()      修订后的块（text 换了，坐标与原文留着）
    → 入库抽取流程           重新抽取实体 / 三元组 / 未确认归属 / 方剂表
    → diff_derived()       与当前结构对比，给出「会多什么、会少什么」
"""

from __future__ import annotations

import re

from typing import Any, Dict, List, Optional, Sequence, Tuple

from ocr.normalize import normalize_text

from .schemas import Block, source_hash_of

MAX_BLOCK_TEXT = 2000          # 单个文本块修订后的长度上限（防止粘贴整篇）
MAX_CHANGES = 500              # 单次提交的块数上限
MAX_REASON = 200               # 修改理由长度上限
MAX_DIFF_ITEMS = 40            # 差异接口每类最多返回多少条（只用于展示）


class CollationInputError(ValueError):
    """更改集不合法（unknown block_ref / 空文本 / 超长 …）→ 路由层翻成 400。"""


# ----------------------------------------------------------------------
# 一、更改集解析与校验
# ----------------------------------------------------------------------

def _norm_ref(value: Any) -> str:
    return str(value or "").strip()


def parse_changes(raw_changes: Any, blocks: Sequence[Block]) -> List[Dict[str, Any]]:
    """把前端提交的更改集规范化成 [{block_ref, line_id, before, after, reason}]。

    规则（宁可报错也不猜）：
      - 只接受 page 内真实存在的 block_ref，未知引用整单拒绝；
      - 同一 block_ref 重复提交 → 拒绝（避免前端 bug 造成"改两次"语义不明）；
      - 修订后文本为空 → 拒绝：清空会连带丢掉该块的证据，应改用「待核」标注；
      - 与原文相同的项直接丢弃，不计入变更集（幂等：重复确认不会堆版本）。
    """
    if raw_changes is None:
        return []
    if not isinstance(raw_changes, list):
        raise CollationInputError("changes 必须是数组")
    if len(raw_changes) > MAX_CHANGES:
        raise CollationInputError(f"一次最多提交 {MAX_CHANGES} 处修改")

    by_ref: Dict[str, Block] = {}
    for b in blocks:
        ref = _norm_ref(b.block_ref) or _norm_ref(b.line_id)
        if ref:
            by_ref[ref] = b

    out: List[Dict[str, Any]] = []
    seen: set = set()
    unknown: List[str] = []
    for item in raw_changes:
        if not isinstance(item, dict):
            raise CollationInputError("changes 的每一项必须是对象")
        ref = _norm_ref(item.get("block_ref") or item.get("ref"))
        if not ref:
            raise CollationInputError("缺少 block_ref")
        if ref in seen:
            raise CollationInputError(f"同一文本块重复提交：{ref}")
        seen.add(ref)
        block = by_ref.get(ref)
        if block is None:
            unknown.append(ref)
            continue
        if block.kind == "small_column_evidence":
            raise CollationInputError(f"{ref} 是图像裁片证据，请校勘对应的正文块")
        text = item.get("text")
        if not isinstance(text, str):
            raise CollationInputError(f"{ref} 的 text 必须是字符串")
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if not text:
            raise CollationInputError(
                f"{ref} 修订后为空：清空会丢掉该块的原文证据；"
                "如果这一块不可用，请保留原样并把结构项标为「待核」")
        if len(text) > MAX_BLOCK_TEXT:
            raise CollationInputError(f"{ref} 修订文本过长（上限 {MAX_BLOCK_TEXT} 字）")
        reason = str(item.get("reason") or "").strip()[:MAX_REASON]
        before = block.text or ""
        if text == before.strip():
            continue                      # 没有实际变化：不记版本
        change = {"block_ref": ref, "line_id": block.line_id or "",
                  "before": before, "after": text, "reason": reason}
        if item.get("annotation_id"):
            aid = item["annotation_id"]
            revision = item.get("annotation_revision")
            if (not isinstance(aid, str) or not re.fullmatch(r"[0-9a-f]{32}", aid)
                    or type(revision) is not int or revision < 1):
                raise CollationInputError("关联批注无效")
            change.update(annotation_id=aid, annotation_revision=revision)
        out.append(change)
    if unknown:
        head = "、".join(unknown[:5])
        more = f" 等 {len(unknown)} 处" if len(unknown) > 5 else ""
        raise CollationInputError(f"找不到对应的文本块：{head}{more}")
    return out


def summarize_changes(changes: Sequence[Dict[str, Any]]) -> str:
    """人读摘要：`3 处修改（R021、R003、R037）`。"""
    if not changes:
        return "无改动"
    refs = [str(item.get("column_id") or item.get("block_ref") or "")
            for change in changes for item in (change.get("column_changes") or [change])]
    shown = "、".join(r.split(":")[-1] for r in refs[:3])
    more = f" 等 {len(refs)} 处" if len(refs) > 3 else ""
    return f"{len(refs)} 处修改（{shown}{more}）"


# ----------------------------------------------------------------------
# 二、应用到文本块
# ----------------------------------------------------------------------

def apply_changes(blocks: Sequence[Block],
                  changes: Sequence[Dict[str, Any]]) -> Tuple[List[Block], List[Dict[str, Any]]]:
    """返回（修订后的块列表, 实际生效的变更集）。

    - text 换成修订文本，text_norm 重新归一（检索用归一文本）；
    - text_original 保持 OCR 原文；quote 同步为修订文本（引用要能命中当前正文）；
    - source_hash 重算（内容变了，指纹必须变），bbox / line_id / reading_order 不动。
    """
    after_by_ref = {}
    applied: List[Dict[str, Any]] = []
    for c in changes:
        ref = _norm_ref(c.get("block_ref"))
        after_by_ref[ref] = c
    out: List[Block] = []
    for b in blocks:
        ref = _norm_ref(b.block_ref) or _norm_ref(b.line_id)
        change = after_by_ref.get(ref)
        clone = Block.from_dict(b.to_dict())
        if change is None:
            # 未改动的块也要保证 text_original 落地（老记录可能没有该字段）
            if not clone.text_original:
                clone.text_original = clone.text
            out.append(clone)
            continue
        before = clone.text or ""
        after = str(change.get("after") if "after" in change else change.get("text") or "")
        if not clone.text_original:
            clone.text_original = before
        clone.text = after
        clone.quote = after
        try:
            clone.text_norm = normalize_text(after)
        except Exception:
            clone.text_norm = after
        clone.source_hash = source_hash_of("ocr", clone.page_id, clone.line_id, after)
        applied.append({"block_ref": ref, "line_id": clone.line_id or "",
                        "before": before, "after": after,
                        "reason": str(change.get("reason") or "")[:MAX_REASON]})
        out.append(clone)
    return out, applied


# ----------------------------------------------------------------------
# 三、结构差异
# ----------------------------------------------------------------------

def _field(obj: Any, key: str, default: Any = "") -> Any:
    """实体/关系既可能是 Entity/Triple 对象（新抽取），也可能是 dict（库里读出的快照）。

    差异比较必须两种形态都能读——否则 dict 走 getattr 全取到空串，
    会把「结构没变」误报成「全都变了」。
    """
    if isinstance(obj, dict):
        value = obj.get(key, default)
    else:
        value = getattr(obj, key, default)
    return default if value is None else value


def _entity_key(e: Any) -> Tuple[str, str, str]:
    return (str(_field(e, "name")), str(_field(e, "type")), str(_field(e, "value")))


def _triple_key(t: Any) -> Tuple[str, str, str]:
    return (str(_field(t, "head")), str(_field(t, "relation")), str(_field(t, "tail")))


def diff_derived(old_entities: Sequence[Any], old_triples: Sequence[Any],
                 new_entities: Sequence[Any], new_triples: Sequence[Any],
                 old_unresolved: Optional[Sequence[Any]] = None,
                 new_unresolved: Optional[Sequence[Any]] = None) -> Dict[str, Any]:
    """结构差异：哪些实体会新增 / 消失，哪些关系会变。

    只按「名称 + 类型 + 值」和「头 + 关系 + 尾」比对，不比较 bbox 与指纹——
    位置不变、证据随文更新属于预期行为，不该被当成结构变化。
    """
    e_old = {_entity_key(e) for e in old_entities}
    e_new = {_entity_key(e) for e in new_entities}
    t_old = {_triple_key(t) for t in old_triples}
    t_new = {_triple_key(t) for t in new_triples}
    e_add, e_del, e_keep = sorted(e_new - e_old), sorted(e_old - e_new), len(e_old & e_new)
    t_add, t_del, t_keep = sorted(t_new - t_old), sorted(t_old - t_new), len(t_old & t_new)
    u_before = len(old_unresolved or [])
    u_after = len(new_unresolved or [])
    return {
        "entities": {"before": len(e_old), "after": len(e_new),
                     "kept": e_keep, "added": [list(x) for x in e_add[:MAX_DIFF_ITEMS]],
                     "removed": [list(x) for x in e_del[:MAX_DIFF_ITEMS]],
                     "added_count": len(e_add), "removed_count": len(e_del)},
        "triples": {"before": len(t_old), "after": len(t_new),
                    "kept": t_keep, "added": [list(x) for x in t_add[:MAX_DIFF_ITEMS]],
                    "removed": [list(x) for x in t_del[:MAX_DIFF_ITEMS]],
                    "added_count": len(t_add), "removed_count": len(t_del)},
        "unresolved": {"before": u_before, "after": u_after},
        "summary": (f"实体 {len(e_old)}→{len(e_new)}（+{len(e_add)} / −{len(e_del)}）；"
                    f"关系 {len(t_old)}→{len(t_new)}（+{len(t_add)} / −{len(t_del)}）；"
                    f"未确认归属 {u_before}→{u_after}"),
    }


def affected_structure(changes: Sequence[Dict[str, Any]],
                       entities: Sequence[Any], triples: Sequence[Any],
                       unresolved: Sequence[Any],
                       tables: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    """现有结构中「引用了被改文本块」的部分：确认后它们会被重建，先给用户看清楚。"""
    refs = {str(c.get("block_ref") or "") for c in changes}
    lines = {str(c.get("line_id") or "") for c in changes if c.get("line_id")}
    ents, tris, uns = [], [], []
    for e in entities:
        if str(_field(e, "block_ref")) in refs or str(_field(e, "line_id")) in lines:
            ents.append({"name": _field(e, "name"), "type": _field(e, "type"),
                         "value": _field(e, "value"), "line_id": _field(e, "line_id")})
    for t in triples:
        evs = {str(x) for x in (_field(t, "evidence_refs", []) or [])}
        for field in ("subject_evidence", "relation_evidence", "condition_evidence"):
            evs.update(str(item.get("block_ref") or item.get("line_id") or "")
                       for item in (_field(t, field, []) or []) if isinstance(item, dict))
        if evs & (refs | lines) or str(_field(t, "line_id")) in lines:
            tris.append({"head": _field(t, "head"), "relation": _field(t, "relation"),
                         "tail": _field(t, "tail"), "line_id": _field(t, "line_id")})
    for u in unresolved or []:
        if str(u.get("line_id") or "") in lines:
            uns.append({"line_id": u.get("line_id", ""), "relation": u.get("relation", ""),
                        "tail": u.get("tail", ""), "reason": u.get("reason", "")})
    cells = set()
    for ti, table in enumerate(tables or []):
        for ri, row in enumerate(table.get("cell_refs") or []):
            for ci, ref in enumerate(row or []):
                if ref in refs or ref in lines:
                    cells.add((ti, ri, ci))
        for ri, row in enumerate(table.get("cell_refs_multi") or []):
            for ci, cell_refs in enumerate(row or []):
                if set(cell_refs or []) & (refs | lines):
                    cells.add((ti, ri, ci))
    return {"entities": ents[:MAX_DIFF_ITEMS], "triples": tris[:MAX_DIFF_ITEMS],
            "unresolved": uns[:MAX_DIFF_ITEMS], "table_cells": len(cells),
            "entity_count": len(ents), "triple_count": len(tris),
            "unresolved_count": len(uns)}
