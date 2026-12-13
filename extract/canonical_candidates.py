"""保守生成可追溯的药味和剂量候选，不改写原文或图谱。"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
from typing import Any

from extract.formula_card_extraction import EvidenceSpan
from extract.formula_rows import _herbs
from extract.llm_validate import is_administration_dose_context
from extract.schema import HERBS, PROCESSING_TERMS
from extract.two_stage_continuation import _CLOSURE
from ocr.normalize import normalize_text


@dataclass
class RecoveredHerbCandidate:
    """记录与原文位置绑定的待审核漏项。"""
    entry_id: str
    formula_name: str
    raw_herb: str
    canonical_herb_candidate: str
    herb_evidence: EvidenceSpan
    candidate_kind: str
    status: str = '待核'
    score: float = 0.0
    signals: list[str] = field(default_factory=list)
    rule_agreed: bool = False

    def to_dict(self):
        return asdict(self)


_WORDS = {normalize_text(x) for x in HERBS}
_WORDS_BY_LENGTH = {length: {word for word in _WORDS if len(word) == length}
                    for length in {len(word) for word in _WORDS}}
_PAIRS = {frozenset(x) for x in ('芩茶', '己已', '桂佳', '栀柜', '芪民', '皂色', '两雨', '分务', '八入', '钱畿', '钱线', '半牛', '芎号', '术木', '夏复', '味昧')}
_PREFIXES = ('炙', '炒', '生', '熟', '制', '蜜', '酒', '醋', '盐')
_SUFFIXES = ('尾', '头', '身', '皮')
_NUM = '一二三四五六七八九十百千万半零〇\\d'
_UNIT = '两兩钱錢分厘釐铢銖枚片升合盏盞'
_DOSE = re.compile(r'^(?:各)?[' + _NUM + r']+[' + _UNIT + r']半?$')
_DOSE_IN_TEXT = re.compile(r'[' + _NUM + r'入]+[' + _UNIT + r'务雨畿线]半?')
_DOSE_FRAGMENT = re.compile(r'[' + _NUM + r']+[两兩钱錢分厘釐]')
_PROCESSING = re.compile(r'(?:' + '|'.join(map(re.escape, sorted(PROCESSING_TERMS, key=len, reverse=True))) + r')+$')
_LEXICON = Path(__file__).resolve().parents[1] / 'data' / 'lexicon' / 'ocr_confusions.json'
try:
    _CONFUSIONS = json.loads(_LEXICON.read_text(encoding='utf-8'))
except (OSError, ValueError):
    _CONFUSIONS = {}
_DOSE_MAP = {k: normalize_text(v) for k, v in _CONFUSIONS.get('剂量单位', {}).items()}
_DOSE_MAP.update({'务': '分', '入': '八', '雨': '两', '畿': '钱', '线': '钱'})
for _wrong, _right in _CONFUSIONS.get('字词纠正', {}).items():
    _wrong, _right = normalize_text(_wrong), normalize_text(_right)
    if _right in _WORDS and len(_wrong) == len(_right):
        _differences = [(a, b) for a, b in zip(_wrong, _right) if a != b]
        if len(_differences) == 1:
            _PAIRS.add(frozenset(_differences[0]))


def _valid(raw: str) -> bool:
    return (raw in _WORDS or any(raw.startswith(p) and raw[len(p):] in _WORDS for p in _PREFIXES)
            or any(raw.endswith(p) and raw[:-len(p)] in _WORDS for p in _SUFFIXES))


def _is_neighbor_safe(block_text: str, start: int, end: int, raw_herb: str) -> bool:
    """检查原文区间，避免将完整药名切碎或吞入剂量。"""
    if not (0 <= start < end <= len(block_text) and block_text[start:end] == raw_herb):
        return False
    raw = normalize_text(raw_herb)
    for a in range(max(0, start - 2), end):
        for b in range(start + 1, min(len(block_text), end + 2) + 1):
            if (a < start or b > end) and a < end and b > start and normalize_text(block_text[a:b]) in _WORDS:
                return False
    if _valid(raw):
        return True
    tail = normalize_text(raw_herb + block_text[end:end + 2])
    if (any(m.start() < len(raw) for m in _DOSE_FRAGMENT.finditer(tail))
            or not re.search(r'[\u3400-\u9fff]', raw)):
        return False
    if re.fullmatch(r'[服煎水酒每日每次各用上右研末吞送调和]+', raw):
        return False
    return True


def evaluate_herb_candidate(raw_herb: str, candidate: str, *, source: str,
                            block_text: str = '', span: tuple[int, int] | None = None,
                            book_herb_counts: dict[str, int] | None = None) -> dict[str, Any]:
    """评估候选；原文等价可确认，形近字只供复核。"""
    raw, cand = normalize_text(raw_herb), normalize_text(candidate)
    result = {'accepted': False, 'status': '', 'source': source, 'signals': [], 'reason': ''}
    if span is not None:
        a, b = span
        if not (0 <= a < b <= len(block_text) and block_text[a:b] == raw_herb):
            result['reason'] = 'invalid_span'
            return result
        if not _is_neighbor_safe(block_text, a, b, raw_herb):
            result['reason'] = 'unsafe_boundary'
            return result
    if raw == cand and _valid(raw):
        return dict(result, accepted=True, status='auto_confirmed', source='variant_auto', signals=['异体等价'])
    if _valid(raw):
        result['reason'] = 'raw_already_valid_herb'
        return result
    if cand not in _WORDS or len(raw) != len(cand) or len(raw) < 2:
        result['reason'] = 'invalid_candidate'
        return result
    diffs = [(a, b) for a, b in zip(raw, cand) if a != b]
    if len(diffs) != 1:
        result['reason'] = 'edit_distance'
        return result
    signals = ['等长一字差']
    if frozenset(diffs[0]) in _PAIRS:
        signals.append('形近字')
    if (book_herb_counts or {}).get(cand, 0):
        signals.append('同书高频')
    return dict(result, accepted=True, status='待核', signals=signals)


def evaluate_dose_candidate(raw_dose: str, candidate: str, *, source: str) -> dict[str, Any]:
    raw, cand = normalize_text(raw_dose), normalize_text(candidate)
    accepted = raw != cand and bool(_DOSE.fullmatch(cand)) and not re.search(r'每[味服次]', raw)
    return {'accepted': accepted, 'status': '待核' if accepted else '', 'source': source,
            'auto_confirm': False, 'reason': 'equivalent' if raw == cand else ''}


def _options(raw: str, counts: dict[str, int] | None, **kwargs):
    options = []
    for word in _WORDS_BY_LENGTH.get(len(normalize_text(raw)), ()):
        verdict = evaluate_herb_candidate(raw, word, source='local_d1', book_herb_counts=counts, **kwargs)
        if verdict['accepted']:
            score = (2 if '形近字' in verdict['signals'] else 0) + (1 if '同书高频' in verdict['signals'] else 0)
            options.append((score, word, verdict))
    return sorted(options, key=lambda x: (x[2]['status'] != 'auto_confirmed', -x[0], x[1]))


def _recover(blocks, formulas, herbs, counts):
    """仅在方名锚点到最后一个已锚定药味之间查找遗漏。"""
    index = {b.block_ref: i for i, b in enumerate(blocks)}
    occupied = {}
    for f in formulas:
        occupied.setdefault(f.evidence.block_ref, []).append((f.evidence.start, f.evidence.end))
    for h in herbs:
        for ev in (h.herb_evidence, h.dose_evidence, h.processing_evidence, h.condition_evidence, h.shared_dose_evidence):
            if ev:
                occupied.setdefault(ev.block_ref, []).append((ev.start, ev.end))
    found = {}
    for formula in formulas:
        members = [h for h in herbs if h.entry_id == formula.entry_id and h.role != 'addition_pending' and h.herb_evidence.block_ref in index]
        if not members or formula.evidence.block_ref not in index:
            continue
        start_i = index[formula.evidence.block_ref]
        last_i = max(index[h.herb_evidence.block_ref] for h in members)
        next_anchors = [index[f.evidence.block_ref] for f in formulas if f.entry_id != formula.entry_id and f.evidence.block_ref in index and index[f.evidence.block_ref] > start_i]
        if next_anchors:
            last_i = min(last_i, min(next_anchors))
        ordered = sorted(members, key=lambda h: (index[h.herb_evidence.block_ref], h.herb_evidence.start))
        for i in range(start_i, last_i + 1):
            block = blocks[i]
            lo = formula.evidence.end if i == start_i else 0
            hi = len(block.text)
            for f in formulas:
                if f.entry_id != formula.entry_id and f.evidence.block_ref == block.block_ref and f.evidence.start >= lo:
                    hi = min(hi, f.evidence.start)
            closure = _CLOSURE.search(block.text, lo)
            stop = re.search(r'上(?:为|為|药|藥)|(?:水|酒)煎|煎服|每服|共研|研(?:为|為)末', block.text[lo:hi])
            if closure:
                hi = min(hi, closure.start())
            if stop:
                hi = min(hi, lo + stop.start())
            normalized_block = normalize_text(block.text)
            rule_hits = _herbs(normalized_block) if len(normalized_block) == len(block.text) else []

            def add(a, b, kind):
                if not (lo <= a < b <= hi) or any(a < y and x < b for x, y in occupied.get(block.block_ref, [])):
                    return
                raw = block.text[a:b]
                if not re.fullmatch(r'[\u3400-\u9fff]{2,4}', raw):
                    return
                opts = _options(raw, counts, block_text=block.text, span=(a, b))
                if not opts:
                    return
                score, word, verdict = opts[0]
                # 非等价漏项必须有已知形近字信号，避免泛化为任意一字替换。
                if verdict['status'] != 'auto_confirmed' and '形近字' not in verdict['signals']:
                    return
                agreed = any(hit['start'] == a and hit['end'] == b for hit in rule_hits)
                signals = list(verdict['signals']) + [kind]
                if agreed:
                    signals.append('规则一致')
                score += (3 if agreed else 0) + (1 if kind == 'before_dose' else 0)
                ev = EvidenceSpan(block.page_id, block.block_ref, block.line_id, a, b, raw, list(block.bbox), block.source_hash)
                item = RecoveredHerbCandidate(formula.entry_id, formula.formula_name, raw, word, ev, kind,
                                              verdict['status'], score, signals, agreed)
                key = (formula.entry_id, block.block_ref, a, b)
                if key not in found or item.score > found[key].score:
                    found[key] = item

            for match in _DOSE_IN_TEXT.finditer(block.text, lo, hi):
                end = match.start()
                prefix = block.text[lo:end]
                proc = _PROCESSING.search(prefix)
                if proc:
                    end = lo + proc.start()
                for length in range(2, 5):
                    add(end - length, end, 'before_dose')
            for left, right in zip(ordered, ordered[1:]):
                li, ri = index[left.herb_evidence.block_ref], index[right.herb_evidence.block_ref]
                if ri - li > 1 or i not in (li, ri):
                    continue
                a = left.herb_evidence.end if i == li else lo
                b = right.herb_evidence.start if i == ri else hi
                if a >= b:
                    continue
                for m in re.finditer(r'[\u3400-\u9fff]+', block.text[a:b]):
                    x, y = a + m.start(), a + m.end()
                    fragment = block.text[x:y]
                    fragment = _DOSE_IN_TEXT.sub(lambda z: ' ' * len(z.group()), fragment)
                    fragment = _PROCESSING.sub(lambda z: ' ' * len(z.group()), fragment)
                    for part in re.finditer(r'[\u3400-\u9fff]{2,4}', fragment):
                        add(x + part.start(), x + part.end(), 'between_herbs')
            if closure or stop:
                break
    return sorted(found.values(), key=lambda x: (-x.score, x.entry_id, index[x.herb_evidence.block_ref], x.herb_evidence.start))


def apply_d1_local_candidates(blocks, formula_records, herb_records, *, book_herb_counts=None):
    """生成候选并保留所有原始记录和定位。"""
    blocks, formulas = list(blocks), list(formula_records)
    herbs = deepcopy(list(herb_records))
    block_map = {b.block_ref: b for b in blocks}
    for herb in herbs:
        normalized = normalize_text(herb.raw_herb)
        if normalized != herb.raw_herb and normalized in _WORDS:
            opts = _options(herb.raw_herb, book_herb_counts, block_text=block_map[herb.herb_evidence.block_ref].text, span=(herb.herb_evidence.start, herb.herb_evidence.end)) if herb.herb_evidence.block_ref in block_map else []
        elif not _valid(normalized):
            ev = herb.herb_evidence
            block = block_map.get(ev.block_ref)
            opts = _options(herb.raw_herb, book_herb_counts, block_text=block.text, span=(ev.start, ev.end)) if block else []
        else:
            opts = []
        if opts:
            score, word, verdict = opts[0]
            herb.canonical_herb_candidate = word
            herb.herb_candidate_source = verdict['source']
            herb.herb_candidate_status = verdict['status']
            herb.herb_candidate_confidence = min(0.9, 0.5 + score * 0.1)
            herb.herb_candidate_signals = verdict['signals']
        doses = [(herb.raw_dose, None)] + [(x.get('dose', ''), x.get('evidence')) for x in herb.dose_candidates if x.get('reason') in ('corrupted_dose_ocr_suspect', 'unanchored_dose')]
        for raw, evidence in doses:
            if not raw:
                continue
            ev_block = block_map.get(evidence.get('block_ref')) if isinstance(evidence, dict) else None
            search_blocks = [ev_block] if ev_block else blocks
            matches = [(b, m) for b in search_blocks for m in re.finditer(re.escape(raw), b.text)]
            if matches and all(is_administration_dose_context(b.text, m.start(), m.end()) for b, m in matches):
                continue
            candidate = normalize_text(raw).translate(str.maketrans(_DOSE_MAP))
            if evaluate_dose_candidate(raw, candidate, source='local_d1')['accepted']:
                herb.canonical_dose_candidate = candidate
                herb.dose_candidate_source = 'local_d1'
                herb.dose_candidate_status = '待核'
                break
    recovered = _recover(blocks, formulas, herbs, book_herb_counts)
    return {'herb_records': herbs, 'recovered_candidates': recovered,
            'stats': {'herb_candidates': sum(bool(h.canonical_herb_candidate) for h in herbs),
                      'dose_candidates': sum(bool(h.canonical_dose_candidate) for h in herbs), 'recovered_candidates': len(recovered)}}
