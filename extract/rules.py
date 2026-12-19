# -*- coding: utf-8 -*-
"""
extract/rules.py —— ② 文本 → 结构化（词典 + 模式，零模型）

保留旧工程 `matcher/extract.py` / `evaluate.py` 的分层思路：抽取与计分分离，
抽取只做确定性规则，不调用任何模型，结果可复现、可审计。

输出两类对象（字段定义见 app/schemas.py）：
  - Entity：药材 / 性味 / 归经 / 功效 / 主治 / 禁忌 / 方剂 / 剂量
  - Triple：候选三元组（去重与冲突处理交给 graph/build.py）

溯源约定：quote 一律取该块的**原文整行** `Block.text`，保证百分百能回原文命中；
          归一后的匹配词只放在 value / name，不改写 quote。

阶段九改造（真实古籍页链路修复）：
  1. 词表从 `data/lexicon/中医术语表.json` 加载（见 extract/schema.py），不再硬编码 11 味药；
  2. 新增**不依赖词典**的模式抽取：方名模式、药名 + 剂量配对、扩展的主治引导词；
  3. 新增**错字容忍**：仅对「本行一个实体都没抽到」且 OCR 置信度偏低的块，用编辑距离 ≤1
     去比词典项，命中记 extractor="rules_fuzzy"；
  4. is_demo 由调用方透传（示例页 True / 真实页 False），不再写死。

确定性要求（tests/test_extract_determinism.py）：
  所有集合遍历都必须显式排序；命中按 (起点, -长度, 词) 排序后去重叠，跨进程可复现。

TODO（下一阶段）：
  - 跨行主语归属仍是启发式（「上文最近药材」+「方名后紧跟组成」），需由本地 LLM 抽取 +
    人工标注共同校验；
  - 增补剂量单位换算、炮制法、配伍关系（君臣佐使）、反面表述（"不可用"）识别。
"""

from __future__ import annotations

import re
import statistics
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from app.config import CONFIG
from app.schemas import Block, Entity, Triple

from .schema import (
    CONTRA_WORDS, DISEASES, DOSE_RE, DOSE_UNITS, EFFECT_WORDS, FORMULA_RE, FORMULAS,
    HERBS, MERIDIAN_WORDS, NATURE_PATTERNS, ZHUZHI_RE, PROCESSING_TERMS,
    is_valid_formula, is_valid_indication,
)

# 旧口径：药名必须紧邻剂量且**命中词典**（TCM_EXTRACT_DOSE_STRICT=1 时启用，便于 A/B）
_DOSE_R = re.compile(r"([一-龥]{1,6}?)\s*(" + DOSE_RE + r")")
# 新口径：任意 1-6 个汉字紧邻剂量，药名段再回查词典；查不到时按尾部汉字兜底
_DOSE_TAIL_R = re.compile(r"([一-龥]{1,6})\s*(" + DOSE_RE + r")")
_ZHUZHI_R = re.compile(ZHUZHI_RE)


def _valid_zhuzhi(match: Optional[re.Match]) -> bool:
    return bool(match and is_valid_indication(match.group(1))
                and not (match.group(0).startswith('主')
                         and not match.group(0).startswith('主治')
                         and match.group(1).startswith(('剂', '劑', '方', '药', '藥'))))

# 「此方 / 前方」类指代：出现时主体应取方名，而不是沿用上文药名
_FORMULA_ANAPHORA = ("此方", "是方", "前方", "本方", "斯方", "此藥", "此药", "此丸", "此散")
_FORMULA_R = re.compile(FORMULA_RE)

# 表格表头：不参与实体抽取（否则「劑量」会被当成剂量值、「藥名」被当成药材）
TABLE_HEADERS = {"藥名", "药名", "劑量", "剂量", "炮製", "炮制", "主治", "功效"}

# 剂量兜底时要去掉的尾部行文用字（「半夏各一錢」的「各」、「共三錢」的「共」）
_TAIL_STOP = set("各共右俱為为入用服下每又加再後后先")
# 药名兜底时要去掉的头部行文用字（「加煉蜜二兩」的「加」）
_HEAD_STOP = set("加共求用入又再每右和調调煮煎為为將将")
# 药名兜底时不允许出现的字（数字与剂量单位）
_NUM_UNITS = set("一二三四五六七八九十百千半0123456789") | DOSE_UNITS
# 药名兜底时不允许出现的虚词 / 版式字：否则「卷之一」会被当成药名、进而把「一合」算成剂量
_NAME_STOP_CHARS = set("之第頁页卷共各右左上下中前后後者也不无無甚每其此")


def _index(terms: Iterable[str]) -> Dict[str, List[str]]:
    """首字索引：只比对同首字的词，避免逐词 in 判断的 O(词表 × 块数) 开销。"""
    idx: Dict[str, List[str]] = {}
    for t in terms:
        if t:
            idx.setdefault(t[0], []).append(t)
    for key in idx:
        idx[key].sort(key=lambda s: (-len(s), s))
    return idx


_FORMULA_IDX = _index(FORMULAS)
_EFFECT_IDX = _index(EFFECT_WORDS)
_MERIDIAN_IDX = _index(MERIDIAN_WORDS)

# 错字容忍用：按词长分桶（只在低置信、且本行零命中的块上跑）
_FUZZY_BY_LEN: Dict[int, List[str]] = {}
for _t in sorted(HERBS | FORMULAS, key=lambda s: (len(s), s)):
    _FUZZY_BY_LEN.setdefault(len(_t), []).append(_t)


def _scan(text: str, idx: Dict[str, List[str]]) -> List[Tuple[int, str]]:
    """词表命中，返回 [(起点, 词)]，**去重叠且长词优先**，顺序完全确定。

    去重叠的意义：`桂枝` 不再从 `桂枝汤` 里被重复算成一个独立药材；
    同一位置多个候选时取最长的那个（`甘草梢` 优先于 `甘草`）。
    """
    if not text:
        return []
    raw: List[Tuple[int, str]] = []
    for i, ch in enumerate(text):
        for term in idx.get(ch, ()):
            if text.startswith(term, i):
                raw.append((i, term))
    raw.sort(key=lambda p: (p[0], -len(p[1]), p[1]))
    out: List[Tuple[int, str]] = []
    last_end = -1
    for pos, term in raw:
        if pos < last_end:
            continue
        out.append((pos, term))
        last_end = pos + len(term)
    return out


def _table_dose_blocks(blocks: List[Block]) -> Optional[set]:
    """判定「三列表格页」并返回其剂量列的块 id 集合；不是表格页返回 None。

    为什么需要：表格页的药名/剂量/炮制是**分开的检测框**，
    `_DOSE_R` 要求「药名紧邻剂量」连写，分开的单元格根本匹配不到；
    而正文里的「一合」又会被误抽成剂量。实测合成表格页因此产生
    9 个剂量 FP + 6 个剂量 FN。

    判据（纯几何，不读 GT）：按 x 中心聚类后恰好 3 列、每列 ≥3 块，
    取 x 升序的中间列为剂量列。列间距阈值取框宽中位数的 0.8 倍。
    """
    # 先剔除页眉/页脚（宽高比 ≥4 的长条），否则页眉的 x 中心会落进剂量列、
    # 把列聚类污染成 4 列，导致整个判据失效。
    items = []
    for b in blocks:
        if not isinstance(b, Block) or not b.text:
            continue
        w = max(1.0, b.bbox[2] - b.bbox[0])
        h = max(1.0, b.bbox[3] - b.bbox[1])
        if w / h >= 4.0:
            continue
        items.append(b)
    if len(items) < 9:
        return None
    widths = [max(1.0, b.bbox[2] - b.bbox[0]) for b in items]
    gap = max(40.0, statistics.median(widths) * 0.8)
    xs = sorted((b.bbox[0] + b.bbox[2]) / 2 for b in items)
    groups: List[List[float]] = [[xs[0]]]
    for x in xs[1:]:
        if x - groups[-1][-1] <= gap:
            groups[-1].append(x)
        else:
            groups.append([x])
    if len(groups) != 3 or min(len(g) for g in groups) < 3:
        return None
    centers = [sum(g) / len(g) for g in groups]
    mid = centers[1]
    tol = gap / 2
    return {id(b) for b in items
            if abs((b.bbox[0] + b.bbox[2]) / 2 - mid) <= tol}


def _pick_main(text: str, words: Iterable[str]) -> str:
    """在多个命中的词典词里挑「主」词，结果**完全确定**。

    阶段五 P0 根因修复：原先用 `max(hits, key=len)`，等长命中时由 set 迭代顺序决定，
    而 Python 的字符串哈希逐进程随机（PYTHONHASHSEED），同一份 OCR 输出会抽出不同实体，
    字段 F1 在 0.5882 / 0.6471 之间随机跳动（与逐列切分无关，OCR 输出逐字节一致）。
    现改为显式排序：**最长优先 → 文本中最先出现 → 字典序兜底**。
    选「最先出现」的依据是古籍行文主次（先述者为主功效），不依赖任何 GT。
    """
    best = ""
    best_key = None
    for w in set(words):
        pos = text.find(w)
        if pos < 0:
            continue
        key = (-len(w), pos, w)
        if best_key is None or key < best_key:
            best, best_key = w, key
    return best


def _edit_distance_at_most_one(a: str, b: str) -> bool:
    """等长或差 1 的两个串是否编辑距离 ≤1（早退实现，只用于错字容忍）。"""
    if a == b:
        return True
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diff = 0
        for x, y in zip(a, b):
            if x != y:
                diff += 1
                if diff > 1:
                    return False
        return diff == 1
    # 长度差 1：短串是否为长串删一字所得
    short, long = (a, b) if la < lb else (b, a)
    i = j = 0
    skipped = False
    while i < len(short) and j < len(long):
        if short[i] == long[j]:
            i += 1
            j += 1
            continue
        if skipped:
            return False
        skipped = True
        j += 1
    return True


def _fuzzy_terms(text: str, max_len: int = 4) -> List[str]:
    """把「整块文本」当成一个候选词，找编辑距离 ≤1 的词典项（顺序确定）。

    为什么只比整块、不滑窗：500+ 味药的词表上做 2 字滑窗，任意两个字都能找到
    距离 ≤1 的药材（「胎前」→ 白前/前胡、「小见」→ 小蓟），误报率极高。
    错字容忍真正要救的是**短单元格**（如「白朮」被识别成「白木」），
    因此限定：块文本长度 2–8、整块参与比对、首字相同（OCR 极少把首字认错到无法对齐）。
    """
    t = (text or "").strip()
    if re.search(r'卷之|方书|方書|第.*页|炼蜜|水煎|煎服|温服|热服|每服|研末|细末|捣碎|不加|引加', t):
        return []
    if not (2 <= len(t) <= 8):
        return []
    terms = _FUZZY_BY_LEN.get(len(t)) or []
    out = [term for term in terms
           if term[0] == t[0] and term != t and _edit_distance_at_most_one(t, term)]
    return sorted(out)


def _resolve_herb(prefix: str) -> Tuple[str, str]:
    """把「剂量前的汉字段」解析成药名，返回 (药名, 抽取器)。

    优先词典：取**最靠右**（最贴近剂量）的命中，同尾位置取更长者——
    「川大黄洛三錢」→ 命中 `川大黄`，而不是 `大黄` 或整段乱码。
    词典没命中时按尾部汉字兜底（标记 rules_dose_ctx，便于人工复核时区分）。
    """
    from .herb_match import matches, excluded_context
    if excluded_context(prefix) or re.match('^(?:[专專主]?治|每服|每用)', prefix):
        return '', ''
    hits = matches(prefix)
    if hits:
        best = max(hits, key=lambda p: (p[0] + len(p[1]), len(p[1]), p[1]))
        return best[1], "rules"
    # 上下文兜底不得吞掉已经可分离的单味炮制。只返回原前缀中的子串。
    tail = prefix
    while tail:
        proc = next((p for p in PROCESSING_TERMS if tail.endswith(p)), None)
        if not proc:
            break
        tail = tail[:-len(proc)]
    while tail and tail[-1] in _TAIL_STOP:
        tail = tail[:-1]
    while tail and tail[0] in _HEAD_STOP:
        tail = tail[1:]
    if len(tail) < 2:
        return "", ""
    cand = tail[-3:] if len(tail) >= 3 else tail
    if re.search(r'炼蜜|加炼|水煎|煎服|温服|热服|每服|研末|细末|捣碎|不加|引加|红肉|牛红|[水酒蜜汤丸散饮膏服煎煮研末引钟盏碗杯]', cand):
        return "", ""
    if len(cand) < 2 or len(cand) > 4:
        return "", ""
    if any(ch in _NUM_UNITS for ch in cand):
        return "", ""
    if any(ch in _NAME_STOP_CHARS for ch in cand):
        return "", ""
    if cand in DISEASES or cand in EFFECT_WORDS or cand in FORMULAS:
        return "", ""
    return cand, "rules_dose_ctx"


def _pair_herb_dose(text: str) -> List[Tuple[str, str, str]]:
    """药名 + 剂量配对（不要求药名在词典内），返回 [(药名, 剂量, 抽取器)]。"""
    out: List[Tuple[str, str, str]] = []
    for m in _DOSE_TAIL_R.finditer(text):
        herb, extractor = _resolve_herb(m.group(1))
        if not herb:
            continue
        out.append((herb, m.group(2).strip(), extractor))
    return out


def _entity(name: str, etype: str, b: Block, value: str = "",
            is_demo: bool = True, extractor: str = "rules") -> Entity:
    """构造带完整溯源字段的实体。"""
    return Entity(
        page_id=b.page_id, bbox=list(b.bbox), line_id=b.line_id,
        quote=b.text, source_hash=b.source_hash,
        name=name, type=etype, value=value or name,
        block_ref=b.block_ref, extractor=extractor, is_demo=is_demo,
    )


def _triple(head: str, relation: str, tail: str, b: Block,
            is_demo: bool = True, subject_rule: str = "") -> Triple:
    """构造带完整溯源字段的三元组。subject_rule 记录主体来源，便于核验复盘。"""
    return Triple(
        page_id=b.page_id, bbox=list(b.bbox), line_id=b.line_id,
        quote=b.text, source_hash=b.source_hash,
        head=head, relation=relation, tail=tail,
        evidence_refs=[b.block_ref or b.line_id],
        subject_rule=subject_rule, is_demo=is_demo,
    )


# 方名模式的前置字白名单：句首 / 标点 / 数量词 / 「治用服」这类方名引导字。
# 没有这条限制时，句尾片段会被误判成方名（真实页实测：「…四肢無力飲」→ 方名「四肢无力饮」）。
_FORMULA_PREV_OK = set("治療疗用服以與与加入下送吞和調调配方丸散丹湯汤飲饮膏")
_FORMULA_PREV_OK |= set("一二三四五六七八九十百0123456789")
_FORMULA_PREV_PUNCT = set("，。、；：,.;:（）()《》「」『』 \t\n")


def _formula_hits(text: str) -> List[Tuple[int, str]]:
    """方名命中：词典优先，模式补漏，两者按区间去重（长词 / 词典词优先）。

    模式抽取是真实古籍页的关键——方书页的方名大多不在教材方剂目录里
    （如「三化湯」「回生丹」），只靠词典会整页归零。
    """
    dict_hits = _scan(text, _FORMULA_IDX)
    spans = [(pos, pos + len(term)) for pos, term in dict_hits]
    out = list(dict_hits)
    for m in _FORMULA_R.finditer(text):
        name = m.group(0)
        nxt = text[m.end()] if m.end() < len(text) else ""
        prev = text[m.start() - 1] if m.start() > 0 else ""
        if not is_valid_formula(name, nxt):
            continue
        if prev and prev not in _FORMULA_PREV_OK and prev not in _FORMULA_PREV_PUNCT:
            continue
        s, e = m.start(), m.end()
        if any(s < de and ds < e for ds, de in spans):   # 与词典命中重叠 → 跳过
            continue
        spans.append((s, e))
        out.append((s, name))
    out.sort(key=lambda p: (p[0], -len(p[1]), p[1]))
    return out


def extract_entities(blocks: Iterable[Block], is_demo: bool = True) -> List[Entity]:
    """规则抽取入口。

    输入：Block 列表；输出：Entity 列表（去重、字段完整、不抛异常）。
    is_demo：示例页 True / 真实页 False，由调用方（app/main.py:_ingest）透传。
    """
    out: List[Entity] = []
    blocks = list(blocks)
    from .formula_rows import extract_formula_rows
    from .herb_match import matches
    from .formula_segments import extract_formula_candidates
    from ocr.normalize import normalize_text

    row_entities = {}
    # 预计算：每页若判定为三列表格，记录其剂量列的块 id（见 _table_dose_blocks）
    dose_cols: dict = {}
    _by_page: dict = {}
    for _b in blocks:
        if isinstance(_b, Block):
            _by_page.setdefault(_b.page_id, []).append(_b)
    for _pid, _bs in _by_page.items():
        _s = _table_dose_blocks(_bs)
        if _s:
            dose_cols[_pid] = _s
        else:
            candidates = extract_formula_candidates(_bs)['candidates']
            for group in extract_formula_rows(_bs, candidates, low_confidence=0)['formulas']:
                if not group.get('name'):
                    continue
                for row in group['rows']:
                    for field, typ in (('herb', '药材'), ('dose', '剂量')):
                        item = row[field]
                        if item and item.get('status') == '已识别' and item.get('source'):
                            src = item['source']['sources'][0]
                            value = normalize_text(item['value'])
                            row_entities.setdefault((_pid, src['line_id']), []).append((value, typ))

    seen = set()
    try:
        for b in blocks:
            if not isinstance(b, Block):
                continue
            text = normalize_text(b.text) if not b.text_norm or b.text_norm == b.text else b.text_norm
            if not text:
                continue

            def add(name: str, etype: str, value: str = "",
                    extractor: str = "rules") -> None:
                key = (b.page_id, b.line_id, etype, name, value)
                if key not in seen:
                    seen.add(key)
                    out.append(_entity(name, etype, b, value,
                                       is_demo=is_demo, extractor=extractor))

            # 禁忌行里的「海藻 / 菘菜」是忌口对象，不再当独立药材入图
            contra_ctx = "忌" in text

            herb_hits = matches(text)
            extras = row_entities.get((b.page_id, b.line_id), [])
            for value, typ in extras:
                if typ == '药材':
                    herb_hits = [(p, h) for p, h in herb_hits if h not in value or h == value]
            for _pos, herb in herb_hits:
                if not (contra_ctx and herb in CONTRA_WORDS):
                    add(herb, "药材")
            for value, typ in extras:
                if not (typ == '药材' and contra_ctx and value in CONTRA_WORDS):
                    add(value, typ, value if typ == '剂量' else '')
            for _pos, formula in _formula_hits(text):
                add(formula.rstrip("方"), "方剂", formula)
            # 性味：去掉被更长命中包含的短词（如「味辛」被「味辛温」包含），
            # 但保留互不包含的并列词（如「无毒」），与 GT 的一行多实体口径一致。
            nature_hits = [m.group(0) for pat in NATURE_PATTERNS
                           for m in [re.search(pat, text)] if m]
            if nature_hits:
                longest = _pick_main(text, nature_hits)
                seen_nature = set()
                for h in sorted(set(nature_hits),
                                key=lambda s: (-len(s), text.find(s), s)):
                    if h not in longest or h == longest:
                        if h not in seen_nature:
                            seen_nature.add(h)
                            add(h, "性味")
            # 剂量：表格页按列位置直取（单元格是分开的检测框，正则匹配不到），
            # 正文页才跑正则。
            #   TCM_EXTRACT_DOSE_STRICT=1 → 回到阶段八行为：药名必须命中词典
            #   默认 0 → 放宽：药名段回查词典，查不到按尾部汉字兜底（标记 rules_dose_ctx）
            if b.page_id in dose_cols:
                # 表头「劑量」本身不是剂量值，排除
                if id(b) in dose_cols[b.page_id] and text not in TABLE_HEADERS:
                    add(text, "剂量", text)
            elif CONFIG.ocr.extract_dose_strict:
                for herb_txt, dose_val in _DOSE_R.findall(text):
                    # 只认词典内的药名：否则「温服一合」「一合」这类会被误抽成剂量
                    if herb_txt.strip() in HERBS:
                        add(dose_val, "剂量", dose_val)
            else:
                for herb_txt, dose_val, _ext in _pair_herb_dose(text):
                    if any(typ == '剂量' and dose_val != value and dose_val in value
                           for value, typ in extras):
                        continue
                    add(dose_val, "剂量", dose_val)
                    if _ext == "rules_dose_ctx":
                        # 词典外药名：按需求保留为药材候选，但标记抽取器便于人工复核
                        add(herb_txt, "药材", extractor=_ext)
            # 功效：GT 每行只标一个主功效，取「最长 + 最先出现」（见 _pick_main）
            eff = _pick_main(text, EFFECT_WORDS)
            if eff:
                add(eff, "功效")
            m = _ZHUZHI_R.search(text)
            if _valid_zhuzhi(m):
                add(m.group(1), "主治", m.group(1))
            for word in sorted(CONTRA_WORDS, key=lambda s: (-len(s), s)):
                if contra_ctx and word in text:
                    add(word, "禁忌")
            # 归经：古籍常见「归某经」，合成集 GT 只标笼统的「脏腑」
            for _pos, word in _scan(text, _MERIDIAN_IDX):
                add(word, "归经")

            # 错字容忍：只在本行「一个药材 / 方剂都没抽到」且 OCR 置信度偏低时启用。
            # 命中记 extractor="rules_fuzzy"，quote 仍是原文整行，不做任何改写。
            # 表格单元格 / 表头 / 纯剂量串一律不参与：「三兩」→「三七/三棱」、「炮製」→「炮姜」
            # 都是实测出来的误报（单元格文本太短，任何两字都能对上某味药）。
            if (CONFIG.ocr.extract_fuzzy
                    and b.kind != "table_cell"
                    and text not in TABLE_HEADERS
                    and not re.fullmatch(DOSE_RE, text)
                    and not any(e.line_id == b.line_id and e.type in {"药材", "方剂"}
                                for e in out)
                    and float(b.conf or 0) < float(CONFIG.ocr.extract_fuzzy_max_conf)):
                for term in _fuzzy_terms(text)[:2]:
                    add(term, "方剂" if term in FORMULAS else "药材",
                        extractor="rules_fuzzy")
    except Exception:
        return out  # 桩不得抛异常，返回已抽到的部分
    return out


def candidate_triples(blocks: Iterable[Block],
                      entities: Optional[Iterable[Entity]] = None,
                      is_demo: bool = True) -> List[Triple]:
    """从原文行生成候选三元组（规则）。

    主体切换规则（阶段十一，替换原「本行药材 → 上文药材 → 当前方名」）：
      1. **最近主体**：每遇到「主体行」就把主语更新为该行主体，主体行是
         —— 含方名 → 方名（方剂）；否则含药名 → 首个非忌口药名（药材）。
         方名优先于同一行里的药名（方名常包含药名，如「藿香正氣湯」）。
      2. 其后没有主体的行（续行：主治 / 功效 / 性味 / 禁忌）沿用最近主体，
         不再让「上文药材」越过方名一直占位。
      3. 「此方 / 前方 / 是方 / 本方 / 斯方」等指代：主体取本页在先出现的方名；
         本页没有方名时不强行归属，记入 audit 的「未确认」并**不产出关系**。
      4. 本页首个主体出现之前的续行（跨页续文）同样不产出关系。
      5. 方剂组成仍按「最近出现过的方名」归属，剂量仍按「药名紧邻剂量」成对抽取。

    输入：Block 列表（entities 参数保留给后续 LLM 抽取结果复用）
    输出：Triple 列表，字段完整（含 subject_rule），不抛异常。
    """
    triples, _skipped = _candidate_triples_audited(blocks, is_demo)
    return triples


def candidate_triples_audited(blocks: Iterable[Block],
                              entities: Optional[Iterable[Entity]] = None,
                              is_demo: bool = True
                              ) -> Tuple[List[Triple], List[Dict[str, Any]]]:
    """候选三元组 + 「未确认归属」审计记录（公开入口，供入库 / 核验 / 单测使用）。"""
    return _candidate_triples_audited(blocks, is_demo)


def _candidate_triples_audited(blocks: Iterable[Block],
                               is_demo: bool = True, *, attribute_lines=None
                               ) -> Tuple[List[Triple], List[Dict[str, Any]]]:
    # These modules import rules: keep imports here to avoid an import cycle.
    from .formula_segments import _Stream, _herb_hits, extract_entry_scopes
    from .formula_rows import extract_formula_rows
    from .herb_match import matches
    from .segment_composition import extract_composition, EQUIV
    from .rule_scope import bind_page
    from ocr.normalize import normalize_text

    pages: Dict[str, List[Block]] = {}
    for block in blocks:
        if isinstance(block, Block):
            pages.setdefault(block.page_id, []).append(block)
    out: List[Triple] = []
    skipped: List[Dict[str, Any]] = []
    trans = str.maketrans(EQUIV)

    def norm(value: str) -> str:
        return normalize_text(value).translate(trans)

    def skip(b: Block, relation: str, tail: str, reason: str) -> None:
        skipped.append(dict(page_id=b.page_id, line_id=b.line_id, relation=relation,
                            tail=tail, reason=reason, bbox=list(b.bbox), quote=b.text,
                            source_hash=b.source_hash, reading_order=b.reading_order))

    def evidence(source: dict) -> list:
        return [dict(block_ref=s['block_ref'], line_id=s['line_id'], bbox=s['bbox'],
                     quote=s['text'], start=s['block_raw_range'][0],
                     end=s['block_raw_range'][1], surface=s['text'])
                for s in source['sources']]

    for page_id in sorted(pages):
        page_start = len(out)
        page = sorted(pages[page_id], key=lambda b: (b.reading_order, b.line_id, b.block_ref))
        scopes = extract_entry_scopes(page)
        seg_res = scopes['segmentation_hints']
        comp_res = extract_composition(page, is_demo=is_demo)
        rows_res = extract_formula_rows(page, seg_res['candidates'], low_confidence=0)
        stream = _Stream(page)
        parts = {p['block'].line_id: p for p in stream.parts}
        block_map = {b.line_id: b for b in page}
        entries = sorted((e for e in scopes['entries']
                          if not norm(e['text']).startswith(('论曰', '論曰'))),
                         key=lambda e: (e['normalized_range'][0], e['normalized_range'][1]))
        for barrier in scopes['barriers']:
            if barrier['kind'] == '疑似新方题':
                src = barrier['source']['sources'][0]
                b = block_map[src['line_id']]
                begin = barrier['source']['normalized_range'][1]
                limit = barrier['passage']['normalized_range'][1]
                pending = [stream.source(begin+p, begin+p+len(h))
                           for p, h in _herb_hits(stream.norm[begin:limit])]
                skipped.append(dict(**barrier, pending_herbs=pending, page_id=page_id, line_id=b.line_id, block_ref=b.block_ref,
                                    quote=b.text, bbox=b.bbox, source_hash=b.source_hash,
                                    relation='归属待核', tail=barrier['source']['text']))
        first_title = entries[0]['normalized_range'][0] if entries else None
        if attribute_lines is not None and first_title is not None:
            attribute_lines.update((page_id, line) for line, part in parts.items() if part['end'] > first_title)
        continuations = [c['normalized_range'] for c in scopes['continuation']]
        if page and re.match(r'^\s*(?:' + '|'.join(map(re.escape, sorted(HERBS, key=lambda x: (-len(x), x)))) +
                             r')\s*(?:味|性|归)', page[0].text_norm or page[0].text):
            continuations = []
        # The candidate's composition range has the stronger structural evidence:
        # it excludes indications and is bounded by preparation.
        authoritative = {s['title_start']: s for s in comp_res['segments'] if s['herb_count'] > 0}
        ranges = [(s['begin'], s['end']) for s in authoritative.values()]
        for group in rows_res['formulas']:
            if not group.get('name') or norm(group['name']['text']).startswith(('论曰', '論曰')):
                continue
            a, z = group['composition']['normalized_range']
            title_start = group['name']['normalized_range'][0]
            seg = authoritative.get(title_start)
            if seg:
                a, z = max(a, seg['begin']), min(z, seg['end'])
                if a >= z:
                    a, z = seg['begin'], seg['end']
                if [a, z] != group['composition']['normalized_range']:
                    candidate = {'page_id': page_id, 'name_status': '有名方',
                                 'name': group['name'], 'start_cue': group['start_cue'],
                                 'composition': stream.source(a, z),
                                 'passage': stream.source(title_start, z),
                                 'continuation': group['continuation'], 'end_reason': '制法服法'}
                    group = extract_formula_rows(page, [candidate], low_confidence=0)['formulas'][0]
            else:
                ranges.append((a, z))
            head = norm(group['name']['text'])
            subject_ev = evidence(group['name'])
            shared_doses = {}
            for row in group['rows']:
                herb = row['herb']
                if herb['status'] != '已识别' or not herb.get('source'):
                    continue
                herb_src = herb['source']
                herb_start, herb_end = herb_src['normalized_range']
                if herb_start < a or herb_end > z:
                    continue
                h = norm(herb['value'])
                h_ev = evidence(herb_src)
                if not seg:
                    hb = block_map[h_ev[0]['line_id']]
                    triple = _triple(head, '组成', h, hb, is_demo, 'segment_scan')
                    triple.subject_evidence = subject_ev
                    triple.relation_evidence = h_ev
                    out.append(triple)
                dose = row['dose']
                if dose and dose.get('status') == '已识别' and dose.get('source'):
                    if seg and dose.get('shared'):
                        da, dz = dose['source']['normalized_range']
                        shared_doses[(da, dz)] = dose
                    d_ev = evidence(dose['source'])
                    db = block_map[d_ev[0]['line_id']]
                    triple = _triple(h, '剂量', norm(dose['value']), db, is_demo, 'same_line')
                    triple.subject_evidence = h_ev
                    triple.relation_evidence = d_ev
                    out.append(triple)

            # 行解析可能漏掉组成扫描支持的异体字（如「枳殼」）。
            # 仅将同一共享剂量前、上一剂量之后的已识别药味补入该剂量。
            if seg and shared_doses:
                dose_ends = sorted({row['dose']['source']['normalized_range'][1]
                                    for row in group['rows'] if row.get('dose')
                                    and row['dose'].get('source')})
                herb_ranges = [row['herb']['source']['normalized_range']
                               for row in group['rows'] if row.get('herb')
                               and row['herb'].get('source')]
                for (da, dz), dose in sorted(shared_doses.items()):
                    previous = max((end for end in dose_ends if end <= da), default=a)
                    d_ev = evidence(dose['source'])
                    for comp in comp_res['relations']:
                        if norm(comp.head) != head or not comp.relation_evidence:
                            continue
                        ev = comp.relation_evidence[0]
                        part = parts.get(ev['line_id'])
                        if not part:
                            continue
                        positions = [part['start'] + i for i, mapping in enumerate(part['alignment'])
                                     if mapping[0] < ev['end'] and ev['start'] < mapping[1]]
                        if (positions and previous <= min(positions) and max(positions) < da
                                and not any(start <= min(positions) < end
                                            for start, end in herb_ranges)):
                            triple = _triple(norm(comp.tail), '剂量', norm(dose['value']),
                                             block_map[d_ev[0]['line_id']], is_demo, 'same_line')
                            triple.subject_evidence = comp.relation_evidence
                            triple.relation_evidence = d_ev
                            out.append(triple)

        for triple in comp_res['relations']:
            ev = triple.relation_evidence[0]
            part = parts.get(ev['line_id'])
            if not part:
                continue
            positions = [part['start'] + i for i, mapping in enumerate(part['alignment'])
                         if mapping[0] < ev['end'] and ev['start'] < mapping[1]]
            if not positions or not any(a <= min(positions) and max(positions) < z for a, z in ranges):
                continue
            triple.head = norm(triple.head)
            triple.tail = norm(triple.tail)
            out.append(triple)

        subject: Optional[Tuple[str, str]] = None
        title_index = 0
        for b in page:
            text = normalize_text(b.text) if not b.text_norm or b.text_norm == b.text else b.text_norm
            if not text:
                continue
            part = parts.get(b.line_id)
            start = part['start'] if part else -1
            end = part['end'] if part else -1
            title_here = False
            while title_index < len(entries) and entries[title_index]['normalized_range'][0] < end:
                ent = entries[title_index]
                subject = (norm(ent['text']), '方剂')
                title_here = True
                title_index += 1
            in_continuation = any(start < z and a < end for a, z in continuations)
            before_title = first_title is not None and start < first_title and not title_here
            in_comp = any(start < z and a < end for a, z in ranges)
            herbs = [h for _, h in matches(text) if h not in CONTRA_WORDS]
            line_herb = herbs[0] if herbs else ''
            # A bare herb in a formula passage is a component, not a new entry.
            explicit_herb = bool(line_herb and re.match(r'^\s*' + re.escape(line_herb) +
                                   r'\s*(?:味|性|归|入[\u4e00-\u9fff]{1,3}经)', text))
            if line_herb and not title_here and not in_continuation and not before_title:
                if not subject or subject[1] != '方剂' or explicit_herb:
                    subject = (line_herb, '药材')
            anaphora = any(w in text for w in _FORMULA_ANAPHORA)
            if anaphora:
                owner = subject[0] if subject and subject[1] == '方剂' else ''
                rule = 'formula_scope'
            elif title_here:
                owner, rule = subject[0], 'same_line'
            elif subject:
                owner = subject[0]
                rule = 'same_line' if subject[1] == '药材' and line_herb == owner else 'carry'
            else:
                owner, rule = '', ''
            if in_continuation or before_title:
                owner = ''
                for herb in herbs:
                    skip(b, '组成', herb, '本页此前没有主体（疑似跨页续文），不强行归属')

            if not in_comp and not (subject and subject[1] == '方剂'):
                for herb, dose, _ in _pair_herb_dose(text):
                    if in_continuation or before_title:
                        skip(b, '剂量', dose, '本页此前没有主体（疑似跨页续文），不强行归属')
                    else:
                        out.append(_triple(herb, '剂量', dose, b, is_demo, 'same_line'))
            for pat in NATURE_PATTERNS:
                m = re.search(pat, text)
                if m:
                    herb_owner = (line_herb if explicit_herb and owner else
                                  (owner if subject and subject[1] == '药材' else ''))
                    if herb_owner:
                        out.append(_triple(herb_owner, '性味', m.group(0), b, is_demo, rule))
                    break
            for _, meridian in _scan(text, _MERIDIAN_IDX):
                if owner and subject and subject[1] == '药材':
                    out.append(_triple(owner, '归经', meridian, b, is_demo, rule))
            m = _ZHUZHI_R.search(text)
            relations = []
            if _valid_zhuzhi(m):
                mentioned = [name for pos, name in _scan(text, _FORMULA_IDX) + _formula_hits(text)
                             if pos + len(name) == m.start() and norm(name) != owner]
                if title_here or not mentioned:
                    relations.append(('主治', m.group(1)))
            eff = _pick_main(text, EFFECT_WORDS)
            if eff:
                relations.append(('功效', eff))
            for relation, tail in relations:
                if owner:
                    out.append(_triple(owner, relation, tail, b, is_demo, rule))
                else:
                    reason = ('指代词但本页无方名可指代（疑似跨页续文）' if anaphora
                              else '本页此前没有主体（疑似跨页续文），不强行归属')
                    skip(b, relation, tail, reason)
            if '忌' in text:
                contra_owner = (line_herb if line_herb and (not subject or subject[1] == '药材' or explicit_herb)
                                else owner)
                contra_rule = 'same_line' if contra_owner and contra_owner == line_herb else 'carry'
                for word in sorted(CONTRA_WORDS, key=lambda s: (-len(s), s)):
                    if word in text:
                        if contra_owner:
                            out.append(_triple(contra_owner, '禁忌', word, b, is_demo, contra_rule))
                        else:
                            skip(b, '禁忌', word, '本页此前没有主体，不强行归属')
        out[page_start:] = bind_page(stream, entries, rows_res['formulas'], out[page_start:], is_demo)
        if entries and '加' in stream.norm:
            from .rule_continuation import local_addition_edges
            links, issues = local_addition_edges(stream, entries, is_demo)
            out.extend(links)
            skipped.extend(issues)
    unique = {}
    for triple in out:
        key = (triple.page_id, triple.entry_id, triple.line_id, triple.head, triple.relation, triple.tail,
               triple.qualifier, triple.ingredient_position())
        if triple.entry_id and triple.relation in ("主治","功效"):
            key += (tuple((e['block_ref'],e['start'],e['end']) for e in triple.relation_evidence),)
        unique.setdefault(key, triple)
    return list(unique.values()), skipped


def extract_all(blocks: Iterable[Block],
                is_demo: bool = True) -> Tuple[List[Entity], List[Triple]]:
    """便捷入口：一次拿到实体与候选三元组（is_demo 默认 True，保持向后兼容）。"""
    entities, triples, _ = extract_all_audited(blocks, is_demo=is_demo)
    return entities, triples


def extract_all_audited(blocks: Iterable[Block],
                        is_demo: bool = True
                        ) -> Tuple[List[Entity], List[Triple], List[Dict[str, Any]]]:
    """同 extract_all，额外返回「未确认归属」审计记录（普通入库走这个入口）。

    与 extract_all 共用同一套规则，实体 / 三元组结果逐条一致；
    多出来的第三项只用于审计，不参与图谱构建、不进问答检索。
    """
    items = list(blocks)
    attribute_lines = set()
    triples, skipped = _candidate_triples_audited(items, is_demo, attribute_lines=attribute_lines)
    from .rule_scope import bind_entities
    entities = bind_entities(extract_entities(items, is_demo=is_demo), triples, items, attribute_lines)
    return entities, triples, skipped
