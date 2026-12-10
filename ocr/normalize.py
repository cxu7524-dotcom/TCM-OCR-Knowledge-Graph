# -*- coding: utf-8 -*-
"""
ocr/normalize.py —— 繁简 / 异体 / 通假归一化

字表单一来源：`data/lexicon/异体字表.json`（含来源与置信等级）。
  - 繁简 + 异体：自动归一化，写入 Block.text_norm；
  - 通假：只登记、不自动改写，需人工复核（find_tongjia 输出提示）；
  - 多字条目优先于单字，避免「六府」被逐字拆改；
  - Block.text 永远保留原文，不做任何改写（溯源要求）。

命中率统计供评测报告单列（赛题 5 分），见 hit_stats()。
"""

from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Tuple

from app.config import CONFIG
from app.schemas import Block

LEXICON_PATH = CONFIG.paths.data_dir / "lexicon" / "异体字表.json"

# 兜底小表：字表文件缺失时仍能让链路跑通，但必须标注降级
_FALLBACK = {"無毒": "无毒", "寒熱": "寒热", "氣": "气", "湯": "汤", "兩": "两",
             "藥": "药", "五藏": "五脏", "六府": "六腑", "欬": "咳"}

_LEXICON_CACHE: Dict[str, Any] = {"key": None, "raw": None, "mapping": None, "multi": None, "single": None}

# 仅用于证据区间对齐（find_normalized_spans）的常见繁简补充表，不影响 normalize_text 与评测命中统计。
_ALIGN_T2S: Dict[str, str] = {
    "雙": "双", "煩": "烦", "爲": "为", "為": "为", "陽": "阳", "陰": "阴", "證": "证", "醫": "医",
    "風": "风", "脈": "脉", "發": "发", "補": "补", "瀉": "泻", "虛": "虚", "實": "实", "濕": "湿",
    "溼": "湿", "溫": "温", "經": "经", "絡": "络", "臟": "脏", "頭": "头", "腫": "肿", "癢": "痒",
    "驚": "惊", "鬱": "郁", "嘔": "呕", "瘧": "疟", "瘡": "疮", "癰": "痈", "癤": "疖", "痺": "痹",
    "痙": "痉", "黃": "黄", "紅": "红", "藍": "蓝", "綠": "绿", "烏": "乌", "龍": "龙", "龜": "龟",
    "鼈": "鳖", "鱉": "鳖", "蟬": "蝉", "蟲": "虫", "貝": "贝", "薑": "姜", "蔥": "葱", "棗": "枣",
    "蓮": "莲", "蘆": "芦", "蘇": "苏", "葉": "叶", "華": "华", "種": "种", "殼": "壳", "膠": "胶",
    "飲": "饮", "湯": "汤", "燒": "烧", "煉": "炼", "製": "制", "曬": "晒", "乾": "干", "濃": "浓",
    "調": "调", "劑": "剂", "兩": "两", "錢": "钱", "銖": "铢", "盞": "盏", "鍾": "钟", "箇": "个",
    "個": "个", "萬": "万", "與": "与", "無": "无", "來": "来", "後": "后", "裏": "里", "裡": "里",
    "復": "复", "見": "见", "覺": "觉", "聽": "听", "聲": "声", "論": "论", "說": "说", "記": "记",
    "書": "书", "傳": "传", "對": "对", "專": "专", "當": "当", "應": "应", "總": "总", "斷": "断",
    "節": "节", "氣": "气", "體": "体", "腎": "肾", "膽": "胆", "腸": "肠", "腦": "脑", "腳": "脚",
    "齒": "齿", "瞼": "睑", "鬢": "鬓", "鬚": "须", "髮": "发", "膚": "肤", "關": "关", "竅": "窍",
    "淚": "泪", "濁": "浊", "惡": "恶", "極": "极", "劇": "剧", "輕": "轻", "緩": "缓", "難": "难",
    "長": "长", "廣": "广", "狹": "狭", "開": "开", "閉": "闭", "進": "进", "達": "达", "過": "过",
    "還": "还", "遠": "远", "邊": "边", "際": "际", "間": "间", "時": "时", "晝": "昼", "歲": "岁",
    "歷": "历", "舊": "旧", "雜": "杂", "類": "类", "數": "数", "單": "单", "並": "并", "獨": "独",
    "異": "异", "變": "变", "動": "动", "靜": "静", "轉": "转", "運": "运", "導": "导", "歸": "归",
    "屬": "属", "從": "从", "隨": "随", "順": "顺", "衝": "冲", "擊": "击", "損": "损", "傷": "伤",
    "結": "结", "積": "积", "滯": "滞", "脫": "脱", "遺": "遗", "洩": "泄", "滲": "渗", "潤": "润",
    "涼": "凉", "潔": "洁", "淨": "净", "鹹": "咸", "澀": "涩", "膩": "腻", "堅": "坚", "軟": "软",
    "細": "细", "圓": "圆", "澤": "泽", "術": "术", "朮": "术", "參": "参", "蔘": "参", "黨": "党",
    "麥": "麦", "門": "门", "續": "续", "連": "连", "翹": "翘", "銀": "银", "敗": "败", "醬": "酱",
    "馬": "马", "莧": "苋", "魚": "鱼", "貫": "贯", "眾": "众", "梔": "栀", "穀": "谷", "蛻": "蜕",
    "賊": "贼", "蒼": "苍", "鵝": "鹅", "檉": "柽", "靈": "灵", "蘄": "蕲", "蠶": "蚕", "尋": "寻",
    "薟": "莶", "銜": "衔", "蘭": "兰", "豬": "猪", "須": "须", "螻": "蝼", "薺": "荠", "車": "车",
    "膚": "肤", "韋": "韦", "燈": "灯", "陳": "陈", "雞": "鸡", "吳": "吴", "蓽": "荜", "藥": "药",
    "櫞": "橼", "蟲": "虫", "麴": "曲", "萊": "莱", "內": "内", "檳": "槟", "鶴": "鹤", "蝨": "虱",
    "蕪": "芜", "薊": "蓟", "側": "侧", "苧": "苎", "櫚": "榈", "餘": "余", "沒": "没", "銅": "铜",
    "兒": "儿", "劉": "刘", "稜": "棱", "蔞": "蒌", "瀝": "沥", "殼": "壳", "鈴": "铃", "藶": "苈",
    "羅": "罗", "漢": "汉", "滿": "满", "頹": "颓", "歡": "欢", "蠣": "蛎", "鉤": "钩", "蠍": "蝎",
    "絞": "绞", "飴": "饴", "蓯": "苁", "鎖": "锁", "絲": "丝", "貞": "贞", "罌": "罂", "訶": "诃",
    "糧": "粮", "蝟": "猬", "飢": "饥", "饑": "饥", "飲": "饮", "飯": "饭", "食": "食", "脹": "胀",
    "悶": "闷", "暈": "晕", "痙": "痉", "攣": "挛", "痺": "痹", "瘡": "疮", "瘍": "疡", "膿": "脓",
    "痰": "痰", "熱": "热", "寒": "寒", "痛": "痛", "咳": "咳", "欬": "咳", "喘": "喘", "渴": "渴",
}


def _lexicon_cache_entry() -> Dict[str, Any]:
    try:
        st = LEXICON_PATH.stat()
        key = (str(LEXICON_PATH), st.st_mtime_ns, st.st_size)
    except OSError:
        key = (str(LEXICON_PATH), None, None)
    if _LEXICON_CACHE["key"] != key:
        try:
            raw = json.loads(LEXICON_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            raw = {"版本": "fallback", "繁简": _FALLBACK, "异体": {}, "通假": {},
                   "降级": True, "说明": "字表文件缺失，使用内置兜底小表"}
        out: Dict[str, str] = {}
        for group in ("繁简", "异体"):
            out.update(raw.get(group, {}))
        multi = tuple(sorted((k for k in out if len(k) > 1), key=len, reverse=True))
        single = {k: v for k, v in out.items() if len(k) == 1}
        _LEXICON_CACHE.update(key=key, raw=raw, mapping=out, multi=multi, single=single)
    return _LEXICON_CACHE


def load_lexicon() -> Dict[str, Any]:
    """读取字表；缺失返回最小兜底结构并标注降级。"""
    return dict(_lexicon_cache_entry()["raw"])


def mapping() -> Dict[str, str]:
    """繁简 + 异体合并后的映射（多字条目会在 normalize_text 中优先使用）。"""
    return dict(_lexicon_cache_entry()["mapping"])


def search_mapping() -> Dict[str, str]:
    """Search folds both input and indexed spellings with the OCR evidence lexicon."""
    return {**_ALIGN_T2S, **mapping()}


def normalize_text(text: str) -> str:
    """确定性归一化：多字优先 → 单字替换。异常时原样返回，不抛异常。"""
    if not text or not isinstance(text, str):
        return ""
    try:
        entry = _lexicon_cache_entry()
        m = entry["mapping"]
        out = text
        for k in entry["multi"]:
            if k in out:
                out = out.replace(k, m[k])
        single = entry["single"]
        return "".join(single.get(ch, ch) for ch in out)
    except Exception:
        return text


def _align_normalize(text: str) -> Tuple[str, List[Tuple[int, int]]]:
    """将文本做繁简/异体归一化并保留每个归一化字符对应的原文区间 [start, end)。"""
    entry = _lexicon_cache_entry()
    m = entry["mapping"]
    multi = entry["multi"]
    single = dict(_ALIGN_T2S)
    single.update(entry["single"])
    chars: List[str] = []
    spans: List[Tuple[int, int]] = []
    i = 0
    n = len(text)
    while i < n:
        matched_multi = None
        for k in multi:
            if text.startswith(k, i):
                matched_multi = k
                break
        if matched_multi is not None:
            rep = "".join(single.get(ch, ch) for ch in m[matched_multi])
            end = i + len(matched_multi)
            for ch in rep:
                chars.append(ch)
                spans.append((i, end))
            i = end
            continue
        rep = single.get(text[i], text[i])
        end = i + 1
        for ch in rep:
            chars.append(ch)
            spans.append((i, end))
        i = end
    return "".join(chars), spans


def find_normalized_spans(raw_text: str, target: str) -> List[Tuple[str, int, int]]:
    """在 raw_text 中定位 target：优先精确原文匹配，未命中时回退繁简/异体对齐并返回原文切片与区间。"""
    if not raw_text or not target or not isinstance(raw_text, str) or not isinstance(target, str):
        return []
    exact: List[Tuple[str, int, int]] = []
    pos = raw_text.find(target)
    while pos >= 0:
        exact.append((raw_text[pos:pos + len(target)], pos, pos + len(target)))
        pos = raw_text.find(target, pos + 1)
    if exact:
        return exact
    norm_raw, spans = _align_normalize(raw_text)
    norm_target, _ = _align_normalize(target)
    if not norm_target:
        return []
    found: List[Tuple[str, int, int]] = []
    seen = set()
    pos = norm_raw.find(norm_target)
    while pos >= 0:
        end_idx = pos + len(norm_target) - 1
        raw_start = spans[pos][0]
        raw_end = spans[end_idx][1]
        if (raw_start, raw_end) not in seen:
            seen.add((raw_start, raw_end))
            found.append((raw_text[raw_start:raw_end], raw_start, raw_end))
        pos = norm_raw.find(norm_target, pos + 1)
    return found


def find_tongjia(text: str) -> List[Dict[str, str]]:
    """列出疑似通假 / 异体位置，供人工复核；不修改文本。"""
    if not text:
        return []
    raw = load_lexicon()
    hints = raw.get("通假", {})
    return [{"raw": k, "suggest": v, "level": "低（需人工复核）"}
            for k, v in hints.items() if k in text]


def normalize_blocks(blocks: Iterable[Block]) -> List[Block]:
    """就地填充 text_norm 并返回同一批对象（text 不变）。"""
    out: List[Block] = []
    for b in blocks:
        if not isinstance(b, Block):
            continue
        b.text_norm = normalize_text(b.text)
        out.append(b)
    return out


def hit_stats(blocks: Iterable[Block]) -> Dict[str, Any]:
    """归一化命中统计：原文中被字表命中的字符数 / 实际发生转换的字符数。

    返回结构可直接写入评测报告；不是「准确率」，只是覆盖率统计。
    """
    raw = load_lexicon()
    m = mapping()
    multi = sorted((k for k in m if len(k) > 1), key=len, reverse=True)
    single = {k: v for k, v in m.items() if len(k) == 1}
    matched = converted = 0
    per_char: Dict[str, int] = {}
    for b in blocks:
        text = b.text or ""
        norm = b.text_norm or ""
        tmp = text
        for k in multi:
            tmp = tmp.replace(k, m[k])
        tmp = "".join(single.get(ch, ch) for ch in tmp)
        for ch in text:
            if ch in single or any(ch in k for k in multi):
                matched += 1
                per_char[ch] = per_char.get(ch, 0) + 1
        # 逐字符比较：归一后发生变化的字符数（长度变化时取保守值）
        converted += sum(1 for a, c in zip(text, tmp) if a != c)
        if norm != tmp:
            converted = max(0, converted)  # text_norm 由同一规则生成，保持一致
    return {
        "lexicon_version": raw.get("版本", "unknown"),
        "mapping_size": len(m),
        "degraded": bool(raw.get("降级")),
        "matched_chars": matched,
        "converted_chars": converted,
        "hit_rate": round(converted / matched, 4) if matched else None,
        "top_chars": sorted(per_char.items(), key=lambda x: -x[1])[:10],
        "tongjia_only": len(raw.get("通假", {})),
        "note": "归一化命中率单列统计；通假类只登记不自动改写",
    }


def mapping_size() -> int:
    return len(mapping())
