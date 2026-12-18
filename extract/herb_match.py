"""药名检索键仅在匹配层使用。返回的长度、位置和值始终来自输入切片。"""

from __future__ import annotations

import json
import re
from pathlib import Path

from ocr.normalize import normalize_text, search_mapping
from .schema import HERBS, DOSE_RE, PROCESSING_TERMS

EXTRA_HERBS = tuple(map(normalize_text, ("白礬", "牙皂角", "朴硝", "連翹", "山梔子", "揀芍", "揀白芍")))
ALIASES = tuple(
    map(
        normalize_text,
        (
            "芍藥",
            "正白苓",
            "吳茱萸",
            "良薑",
            "殭蠶",
            "正嫩烏藥",
            "真鴉片",
            "石草霜",
            "西牛黃",
            "麝香",
        ),
    )
)
EQUIV = {"殼": "壳", "羗": "羌"}
FOLD = str.maketrans({k: v for k, v in {**search_mapping(), **EQUIV}.items() if len(k) == len(v) == 1})
# 只用于词条的字形检索，不改通用搜索、标题或证据值。
_LOCAL = str.maketrans({"礬": "矾", "蠟": "蜡", "殻": "壳"})
_WORDS = {
    "梹榔": ("槟榔", "https://dict.variants.moe.edu.tw/dictView.jsp?ID=22135"),
    "蓽撥": ("荜茇", "https://dict.revised.moe.edu.tw/dictView.jsp?ID=18025"),
}


def key(text):
    """调用方传入流中的文本。禁止用异名改写该文本后再算坐标。"""
    return text.translate(FOLD).translate(_LOCAL)


def _entry(raw, canonical, tier, source, method, part=""):
    return dict(form=raw, canonical_candidate=canonical, tier=tier, source=source, method=method, part=part)


def _vocabulary():
    words = {}
    for h in sorted(HERBS):
        words.setdefault(key(h), _entry(h, h, "general", "中医术语表.json", "通用词条"))
    for h in EXTRA_HERBS + ALIASES:
        words.setdefault(key(h), _entry(h, "", "legacy", "原有配伍补充词", "旧版词形"))
    for h, (canonical, ref) in _WORDS.items():
        words[key(normalize_text(h))] = _entry(h, canonical, "general", ref, "整词异写")
    resource = Path(__file__).resolve().parents[1] / "data/lexicon/药材分层词形.json"
    for t in json.loads(resource.read_text(encoding="utf8"))["terms"]:
        k = key(normalize_text(t["form"]))
        if not k or k in words:
            raise ValueError("药名为空或字形冲突 " + t["form"])
        words[k] = _entry(t["form"], t["canonical"], t["layer"], t["source"], t["status"])
    return words


WORDS = _vocabulary()


def index(words):
    out = {}
    for word in sorted(words, key=lambda s: (-len(s), s)):
        out.setdefault(word[0], []).append(word)
    return out


GENERAL = index(k for k, v in WORDS.items() if v["tier"] != "composition")
INGREDIENTS = index(WORDS)
LOOKAHEAD = max(map(len, WORDS)) - 1


_EXCLUDED = re.compile(r"禁[用服食]|忌[用服食]?|[勿莫不][可宜得]?[用服食]|[误誤]服|慎用|切勿|不可[同并並]用")


def excluded_context(text):
    return bool(_EXCLUDED.search(text))


def excluded(stream, pos, *, fallback=False):
    """候选还没截去左文时排除禁服、误服等提及。无可靠配伍段时排除主治列。"""
    part = next((p for p in stream.parts if p["start"] <= pos < p["end"]), None)
    if not part:
        return False
    prefix = stream.norm[part["start"] : pos].lstrip()
    clause = re.split(r"[，。；,;]", prefix)[-1]
    return bool(excluded_context(clause) or fallback and re.match(r"(?:主|专|專)?治|功效|每[服用]", clause))


def _anchored(text, start, next_pos):
    """专词须有紧邻的量、串列或炮制证据。正常正文不能单靠词形触发。"""
    gap = text[start:next_pos].lstrip(" ，、,")
    while gap:
        proc = next((p for p in PROCESSING_TERMS if gap.startswith(p)), None)
        if not proc:
            break
        gap = gap[len(proc) :]
    if not gap and next_pos < len(text):
        return True
    return bool(re.match(r"(?:各|俱)?(?:等分|少许|" + DOSE_RE + r")", gap))


def matches(text, *, composition=False):
    from .rules import _scan

    folded = key(text)
    if not composition:
        hits = _scan(folded, GENERAL)
    else:
        selected = []
        bound = len(text)
        for p, h in reversed(_scan(folded, INGREDIENTS)):
            if WORDS[h]["tier"] == "composition" and not _anchored(text, p + len(h), bound):
                # 未通过结构检查时恢复被长词遮住的普通药名。
                fallback = [(p + i, t) for i, t in _scan(h, GENERAL)]
                selected.extend(reversed(fallback))
                if fallback:
                    bound = fallback[0][0]
                continue
            selected.append((p, h))
            bound = p
        hits = reversed(selected)
    return [(p, text[p : p + len(h)]) for p, h in hits]


# 字面部位按完整词形记录，不据部位直接改写药材身份。
_PARTS = {
    key(normalize_text(h)): h[-1]
    for h in (
        "当归头",
        "当归身",
        "当归尾",
        "归头",
        "归身",
        "归尾",
        "薄荷叶",
        "栀子仁",
        "甘草梢",
        "甘草节",
        "远志肉",
        "茯苓皮",
        "绿豆衣",
        "黄芪皮",
        "川楝肉",
        "三七花",
        "砂仁花",
        "三七叶",
        "枸杞叶",
        "菊花叶",
        "银花叶",
    )
}
_DIRECTIONS = {"滑石": "南", "沙参": "南北", "五味子": "南北", "柴胡": "南北"}


def directional_prefix(text, pos, term, stream, offset):
    """方位无法可靠标准化。只保留有独立大字和小字剂量佐证的完整原文。"""
    if not pos or not stream or text[pos - 1] not in _DIRECTIONS.get(key(term), ""):
        return False
    spans, index = stream.segment_index
    i = index.get(offset + pos - 1)
    if i is None or i + 1 >= len(spans):
        return False
    _, b, main = spans[i]
    c, d, after = spans[i + 1]
    return (
        b == c == offset + pos + len(term)
        and main["seg_type"] == "large"
        and main["_block_ref"] == after["_block_ref"]
        and after["seg_type"] in ("dual_right", "single_track")
        and bool(re.fullmatch(DOSE_RE, stream.norm[c:d]))
    )


def describe(field):
    raw = field["source"]["text"]
    k = key(field["source"]["text_norm"])
    item = WORDS.get(k)
    if field.get("status") != "已识别":
        item = _entry(raw, "", "unknown", "药量上下文或版面", "待核")
    if not item and k and k[0] in _DIRECTIONS.get(k[1:], ""):
        item = _entry(raw, "", "composition", "独立大字药名与小字量", "方位修饰待核")
    if not item and k[:1] in ("正", "真") and k[1:] in WORDS:
        # 品质修饰保留在原文边界，整词异写的依据只对应内部药名。
        item = dict(WORDS[k[1:]], modifier=raw[:1], matched_key=k[1:])
    if not item:
        item = _entry(raw, "", "legacy", "配伍列或加减串", "前后修饰")
    return dict(item, raw=raw, key=k, part=raw[-1:] if k in _PARTS else "")
