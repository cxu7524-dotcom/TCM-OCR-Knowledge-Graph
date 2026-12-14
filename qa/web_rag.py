# -*- coding: utf-8 -*-
"""
qa/web_rag.py —— 外部权威中医古籍检索补充（Web RAG + 独立 SQLite 缓存）

定位与硬约束：
  1. 严格与本库已识别知识库隔离：绝不写入 pages / blocks / entities / triples 表，
     仅在独立的 web_rag_cache 表缓存外部抓取记录，不影响本库评测与拒答口径；
  2. 个人诊疗 / 处方 / 剂量 / 疗效类越界问题一票拦截，不发起任何联网请求；
  3. 仅采信权威中医古籍来源（默认免 Key 直连中文维基文库 MediaWiki 原文 API；
     若配置 Tavily / Bocha 密钥，则叠加权威古籍域名白名单检索），坚决排除营销号与问答社区；
  4. 必须抓取真实古籍正文原文片段，并附带 [W1][W2] 编号与来源链接；
     抓不到可靠原文时明确说明“未在权威古籍源中检索到可核验原文”，禁止模型凭记忆编造。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from app import store
from app.config import CONFIG
from app.schemas import norm_for_match
from ocr.normalize import _ALIGN_T2S, normalize_text

from . import corpus_search, llm_client
from . import prompt as prompt_mod
from .disclaimer import DISCLAIMER, out_of_scope_note
from .refuse import is_out_of_scope

logger = logging.getLogger("tcm.web_rag")

_WIKISOURCE_API = "https://zh.wikisource.org/w/api.php"
_USER_AGENT = "TCM-Ancient-OCR-QA/1.0 (+https://localhost)"

# 白名单权威古籍/中医文献域名（用于可选搜索 API 过滤）
TRUSTED_DOMAINS = (
    "zh.wikisource.org",
    "ctext.org",
    "zysj.com.cn",
    "zhongyishijia.com",
    "zhongyibaodian.com",
    "guoxuedashi.net",
    "tcmip.cn",
)

# 中医古籍书名/篇名加权特征词（帮助维基文库从海量古籍中把医书排到前面）
_TCM_TITLE_HINTS = (
    "伤寒", "金匮", "本草", "医宗", "千金", "外科", "奇效", "温病", "温疫",
    "景岳", "和剂局", "神农", "内经", "素问", "灵枢", "丹溪", "脾胃", "医方",
    "名医别录", "圣济", "普济", "医统", "医案", "药性", "汤头", "痘", "方论",
    "方书", "医林", "医贯", "医门", "证治", "脉经", "难经", "针灸", "医说",
    "妇人", "小儿", "幼科", "眼科", "喉科", "正骨", "医话", "杂病", "良方",
    "药", "方", "医", "汤", "散", "丸",
)

_SKIP_TITLE_HINTS = (
    "目录", "索引", "消歧义", "年表", "序", "跋", "凡例", "分类:",
    "判决书", "裁定书", "起诉书", "通知", "公告", "条例", "办法", "批复", "命令", "合同", "纠纷",
)
_W_CITE_RE = re.compile(r"\[W(\d{1,2})\]")

# 复用项目现成中医药繁简表构造「简→繁」转换表（供中文维基文库古籍精准检索）
_S2T_MAP: Dict[str, str] = {}
for _trad, _simp in _ALIGN_T2S.items():
    if len(_trad) == 1 and len(_simp) == 1 and _trad != _simp and _simp not in _S2T_MAP:
        _S2T_MAP[_simp] = _trad
# 补齐常用方剂/医书字
_S2T_MAP.update({"汤": "湯", "药": "藥", "医": "醫", "证": "證", "风": "風", "热": "熱", "气": "氣",
                 "虚": "虛", "实": "實", "阴": "陰", "阳": "陽", "补": "補", "泻": "瀉", "经": "經",
                 "脉": "脈", "归": "歸", "当": "當", "黄": "黃", "姜": "薑", "参": "參", "术": "朮",
                 "论": "論", "书": "書", "录": "錄", "鉴": "鑑", "匮": "匱", "剂": "劑", "饮": "飲",
                 "伤": "傷", "温": "溫", "湿": "濕", "疮": "瘡", "痈": "癰", "肿": "腫", "产": "產",
                 "妇": "婦", "儿": "兒", "头": "頭", "细": "細", "陈": "陳", "泽": "澤", "莲": "蓮",
                 "芦": "蘆", "枣": "棗", "麦": "麥", "连": "連", "贝": "貝", "龙": "龍", "龟": "龜",
                 "猪": "豬", "鸡": "雞", "鱼": "魚", "虫": "蟲", "马": "馬", "车": "車", "两": "兩",
                 "钱": "錢", "圣": "聖", "济": "濟", "备": "備", "广": "廣", "独": "獨", "续": "續"})


def _to_traditional(text: str) -> str:
    return "".join(_S2T_MAP.get(ch, ch) for ch in str(text or ""))


def _norm_zh(text: str) -> str:
    """简繁统一归一化，供古籍标题/正文与现代简体检索词精准比对。"""
    s = normalize_text(str(text or ""))
    s = "".join(_ALIGN_T2S.get(ch, ch) for ch in s)
    return norm_for_match(s)


def _strip_wikitext(raw: str) -> str:
    """将 MediaWiki 原始 wikitext 清洗为干净的古籍纯文本（保留维基文库双行夹注 {{*|...}}）。"""
    text = str(raw or "")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.S | re.I)
    text = re.sub(r"\[\[(?:Category|分类|分類):[^\]]+\]\]", "", text, flags=re.I)
    # 去除繁简转换语法 -{卷}- -> 卷
    text = re.sub(r"-\{([^{}|]+)\}-", r"\1", text)
    # 中文维基文库用 {{*|...}} 或 {{雙行夾注|...}} 表示古籍夹注，还原为括号原文
    text = re.sub(r"\{\{\s*(?:\*|雙行夾注|双行夹注|小字|注)\s*\|([^{}]*)\}\}", r"（\1）", text)
    # 逐层剥离其余头部/版权/排版模板（如 {{header|...}} {{PD-old}}）
    for _ in range(8):
        new_text = re.sub(r"\{\{[^{}]*\}\}", "", text)
        if new_text == text:
            break
        text = new_text
    # 保留内部链接显示文字 [[目标|显示]] -> 显示，[[词]] -> 词
    text = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"\[\[([^\]]+)\]\]", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"'{2,}", "", text)
    text = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M")


def _ensure_cache_table() -> None:
    store.init_db()
    conn = store.connect()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS web_rag_cache (
                cache_key TEXT PRIMARY KEY,
                query_text TEXT NOT NULL,
                provider TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                fetched_at REAL NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def _cache_key(query: str, provider: str) -> str:
    norm = re.sub(r"\s+", "", norm_for_match(query))
    raw = f"{provider.lower()}::{norm}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_cache(key: str, *, allow_expired: bool = False) -> Optional[dict]:
    try:
        _ensure_cache_table()
        conn = store.connect()
        try:
            row = conn.execute(
                "SELECT payload_json, fetched_at FROM web_rag_cache WHERE cache_key=?",
                (key,),
            ).fetchone()
        finally:
            conn.close()
        if not row:
            return None
        payload_json, fetched_at = row[0], float(row[1] or 0.0)
        ttl_secs = max(60, int(CONFIG.web_search.cache_ttl_hours) * 3600)
        if not allow_expired and (time.time() - fetched_at) > ttl_secs:
            return None
        data = json.loads(payload_json)
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _write_cache(key: str, query: str, provider: str, payload: dict) -> None:
    try:
        _ensure_cache_table()
        conn = store.connect()
        try:
            conn.execute(
                """
                INSERT INTO web_rag_cache(cache_key, query_text, provider, payload_json, fetched_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    query_text=excluded.query_text,
                    provider=excluded.provider,
                    payload_json=excluded.payload_json,
                    fetched_at=excluded.fetched_at
                """,
                (key, query[:500], provider, json.dumps(payload, ensure_ascii=False), time.time()),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("外部古籍缓存写入跳过：%s", type(exc).__name__)


def build_web_queries(question: str) -> Tuple[List[str], List[str]]:
    """把自然语言问题提炼为适合古籍全文搜索的检索词 + 锚点词（自动产出繁体变体）。"""
    q = str(question or "").strip()
    q_norm = norm_for_match(q)
    entities: List[str] = []

    # 1) 书名号内容
    for m in re.finditer(r"《([^》]{2,14})》", q):
        t = norm_for_match(m.group(1))
        if t and t not in entities:
            entities.append(t)

    # 2) 方剂名模式（如 理中汤 / 桂枝汤 / 四君子汤 / 逍遥散 / 六味地黄丸）
    for m in re.finditer(r"([\u4e00-\u9fa5]{1,6}(?:汤|散|丸|饮|膏|丹|煎|方|露|汤头))", q_norm):
        cand = re.sub(r"^(?:请问|关于|有关|这个|该|用|服|吃|治|什么|哪些|哪个)", "", m.group(1))
        if 2 <= len(cand) <= 8 and cand not in entities and cand not in {"什么方", "哪些方", "药方", "汤方", "处方", "方剂"}:
            entities.append(cand)

    # 3) 已知药材 / 方剂 / 检索核心词
    terms, extras = corpus_search.expand_terms(q)
    generic = {"什么", "哪些", "如何", "怎么", "请问", "介绍一下", "主治", "功效", "组成", "作用",
               "原文", "出处", "出自", "哪本", "本古籍", "记载", "区别", "意思", "方剂", "药材", "古籍", "中医", "中药", "分别"}
    for t in terms:
        tn = norm_for_match(t)
        if len(tn) >= 2 and tn not in generic and tn not in entities:
            # 去掉黏连的问句尾巴（如“理中汤的主治和组成是什么”里的“理中汤”）
            sub_clean = re.sub(r"(?:的)?(?:主治|功效|组成|成分|作用|禁忌|用法|用量|出处|原文|区别|意思|是什么|有哪些|分别是什么).*", "", tn).strip()
            pick = sub_clean if len(sub_clean) >= 2 else tn
            if pick and pick not in generic and pick not in entities:
                entities.append(pick)

    if not entities:
        cleaned = re.sub(r"[？?！!。，,；;：:《》「」\s]+", " ", q_norm).strip()
        cleaned = re.sub(r"(?:请问|介绍一下|是什么|有哪些|怎么|如何|主治|组成|功效)", " ", cleaned).strip()
        for seg in cleaned.split():
            if len(seg) >= 2 and seg not in entities:
                entities.append(seg[:12])

    queries: List[str] = []
    for ent in entities[:2]:
        trad = _to_traditional(ent)
        if trad and trad not in queries:
            queries.append(trad)
        if ent and ent not in queries:
            queries.append(ent)
    if extras:
        trad_extra = _to_traditional(extras[0])
        if entities:
            combo = f"{_to_traditional(entities[0])} {trad_extra}"
            if combo not in queries:
                queries.append(combo)
        elif trad_extra not in queries:
            queries.append(trad_extra)

    anchors = list(dict.fromkeys([
        _norm_zh(x) for x in (entities + extras) if len(_norm_zh(x)) >= 2
    ]))
    return queries[:3], anchors


def _http_get_json(url: str, timeout: float) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _http_post_json(url: str, payload: dict, headers: dict, timeout: float) -> dict:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    all_headers = {"Content-Type": "application/json", "User-Agent": _USER_AGENT, **headers}
    req = urllib.request.Request(url, data=data, method="POST", headers=all_headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _title_tcm_score(title: str) -> int:
    tn = _norm_zh(title)
    if any(bad in tn for bad in _SKIP_TITLE_HINTS):
        return -50
    score = 0
    for hint in _TCM_TITLE_HINTS:
        if hint in tn:
            score += 20 if len(hint) >= 2 else 6
    # 子页面（如《伤寒论/辨太阳病脉证并治》）往往是具体卷篇原文，比总目录更有价值
    if "/" in title:
        score += 12
    return score


def _extract_best_excerpt(full_text: str, anchors: List[str], *,
                          title: str = "", max_chars: int = 300) -> Tuple[str, int]:
    """从抓回来的古籍纯文本正文中，按核心锚点定位截取连续完整原文片段。"""
    text = re.sub(r"\r\n?", "\n", str(full_text or ""))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text) < 12:
        return "", 0

    norm_full = _norm_zh(text)
    if not norm_full:
        return "", 0

    raw_paras = [p.strip() for p in re.split(r"\n+", text) if len(p.strip()) >= 2]
    if not raw_paras:
        raw_paras = [text]

    best_excerpt = ""
    best_hits = 0
    best_score = 0.0
    for i, para in enumerate(raw_paras):
        if para.count("·") > 6 or para.count("|") > 3:
            continue
        window = para
        j = i + 1
        while len(window) < 220 and j < len(raw_paras) and (j - i) <= 8:
            nxt = raw_paras[j]
            if nxt.count("·") <= 6 and nxt.count("|") <= 3:
                window = window + "\n" + nxt
            j += 1
        wn = _norm_zh(window)
        hit_anchors = [a for a in anchors if a in wn]
        if not hit_anchors:
            continue
        score = sum(len(a) * 10 for a in hit_anchors) + min(len(window), 280) * 0.08
        if score > best_score:
            best_score = score
            best_hits = len(hit_anchors)
            best_excerpt = window

    # 独立方剂条页（如《長沙方歌括/桂枝湯》）方名在标题里，正文直接写药味与主治
    if not best_excerpt and title:
        title_hits = [a for a in anchors if a in _norm_zh(title)]
        if title_hits:
            clean_paras = [p for p in raw_paras if p.count("·") <= 6 and p.count("|") <= 3]
            if clean_paras:
                best_excerpt = "\n".join(clean_paras[:8])
                best_hits = len(title_hits)

    if not best_excerpt:
        return "", 0

    if len(best_excerpt) > max_chars:
        bn = _norm_zh(best_excerpt)
        pos = min((bn.find(a) for a in anchors if a in bn), default=0)
        start = max(0, pos - 60)
        end = min(len(best_excerpt), start + max_chars)
        snippet = best_excerpt[start:end].strip()
        if start > 0:
            cut = re.search(r"[。！？；\n]", snippet[:40])
            if cut:
                snippet = snippet[cut.end():].strip()
        if end < len(best_excerpt):
            last_punc = max(snippet.rfind("。"), snippet.rfind("；"), snippet.rfind("\n"))
            if last_punc >= int(max_chars * 0.55):
                snippet = snippet[:last_punc + 1].strip()
            else:
                snippet = snippet + "……"
        best_excerpt = snippet

    return best_excerpt, best_hits


def _search_wikisource(queries: List[str], anchors: List[str], *,
                       max_sources: int, timeout: float) -> List[Dict[str, object]]:
    """通过中文维基文库官方 MediaWiki API 检索并抓取干净的古籍原文正文。"""
    candidates: Dict[str, dict] = {}
    for q in queries:
        if not q:
            continue
        # 繁体原词优先精确搜，避免额外词把经典方剂冲掉
        search_terms = [q]
        if len(q) <= 8 and " " not in q:
            search_terms.append(f"{q} 醫")
        for st in search_terms:
            params = urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": st,
                "srnamespace": "0",
                "srlimit": "8",
                "format": "json",
            })
            data = _http_get_json(f"{_WIKISOURCE_API}?{params}", timeout=timeout)
            items = ((data.get("query") or {}).get("search")) or []
            for item in items:
                title = str(item.get("title") or "").strip()
                if not title or title in candidates:
                    continue
                t_score = _title_tcm_score(title)
                if t_score < 0:
                    continue
                snip = re.sub(r"<[^>]+>", "", str(item.get("snippet") or ""))
                snip_hits = sum(1 for a in anchors if a in _norm_zh(title + " " + snip))
                # 仅保留中医典籍或标题/摘录明确命中核心词且非现代法务文书的页面
                if t_score == 0 and snip_hits == 0:
                    continue
                leaf_norm = _norm_zh(title.rsplit("/", 1)[-1])
                exact_bonus = 120 if any(leaf_norm == a for a in anchors) else (
                    50 if any(a in leaf_norm for a in anchors) else 0
                )
                candidates[title] = {
                    "title": title,
                    "rank_score": t_score + snip_hits * 25 + exact_bonus,
                }
            if len(candidates) >= 8:
                break
        if len(candidates) >= 6:
            break

    if not candidates:
        return []

    ranked_titles = [
        c["title"]
        for c in sorted(candidates.values(), key=lambda x: (-x["rank_score"], x["title"]))[:6]
    ]

    # 批量抓取维基文库纯文本古籍正文（同时拉 extracts 和 revisions，兜底模板页面）
    params = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts|revisions|info",
        "explaintext": "1",
        "exsectionformat": "plain",
        "exlimit": "max",
        "rvprop": "content",
        "rvslots": "main",
        "inprop": "url",
        "titles": "|".join(ranked_titles),
        "format": "json",
    })
    pages_data = _http_get_json(f"{_WIKISOURCE_API}?{params}", timeout=timeout)
    pages = ((pages_data.get("query") or {}).get("pages")) or {}

    fetched_at = _now_iso()
    results: List[Tuple[int, Dict[str, object]]] = []
    for page in pages.values():
        if not isinstance(page, dict) or page.get("missing") is not None:
            continue
        title = str(page.get("title") or "").strip()
        extract = str(page.get("extract") or "").strip()
        if len(extract) < 20:
            revs = page.get("revisions") or []
            if revs and isinstance(revs[0], dict):
                raw_wt = (((revs[0].get("slots") or {}).get("main") or {}).get("*")) or ""
                cleaned_wt = _strip_wikitext(raw_wt)
                if len(cleaned_wt) > len(extract):
                    extract = cleaned_wt
        url = str(page.get("fullurl") or f"https://zh.wikisource.org/wiki/{urllib.parse.quote(title)}")
        if not extract:
            continue
        excerpt, hit_cnt = _extract_best_excerpt(extract, anchors, title=title, max_chars=300)
        if not excerpt or hit_cnt <= 0:
            continue
        leaf_norm = _norm_zh(title.rsplit("/", 1)[-1])
        exact_bonus = 120 if any(leaf_norm == a for a in anchors) else (
            40 if any(a in leaf_norm for a in anchors) else 0
        )
        rank = _title_tcm_score(title) + hit_cnt * 30 + exact_bonus
        results.append((rank, {
            "site": "中文维基文库",
            "domain": "zh.wikisource.org",
            "title": title,
            "quote": excerpt,
            "url": url,
            "fetched_at": fetched_at,
            "source_grade": "古籍文献库",
        }))

    results.sort(key=lambda x: (-x[0], str(x[1]["title"])))
    return [item for _, item in results[:max_sources]]


def _search_tavily(queries: List[str], anchors: List[str], *,
                   max_sources: int, timeout: float) -> List[Dict[str, object]]:
    """可选：使用 Tavily Search API 仅在白名单权威古籍站点中检索原文。"""
    api_key = (os.environ.get("TCM_TAVILY_API_KEY") or os.environ.get("TCM_WEB_SEARCH_API_KEY") or "").strip()
    if not api_key or not queries:
        return []
    body = {
        "api_key": api_key,
        "query": f"{queries[0]} 中医古籍 原文",
        "search_depth": "basic",
        "max_results": max(4, max_sources + 2),
        "include_domains": list(TRUSTED_DOMAINS),
        "include_raw_content": True,
    }
    data = _http_post_json("https://api.tavily.com/search", body, {}, timeout=timeout)
    fetched_at = _now_iso()
    out: List[Dict[str, object]] = []
    for item in data.get("results") or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        host = urllib.parse.urlsplit(url).hostname or ""
        if not any(host == d or host.endswith("." + d) for d in TRUSTED_DOMAINS):
            continue
        raw = str(item.get("raw_content") or item.get("content") or "").strip()
        excerpt, hit_cnt = _extract_best_excerpt(raw, anchors, max_chars=300)
        if not excerpt or hit_cnt <= 0:
            continue
        out.append({
            "site": host,
            "domain": host,
            "title": str(item.get("title") or host).strip(),
            "quote": excerpt,
            "url": url,
            "fetched_at": fetched_at,
            "source_grade": "权威古籍源",
        })
        if len(out) >= max_sources:
            break
    return out


def _search_bocha(queries: List[str], anchors: List[str], *,
                  max_sources: int, timeout: float) -> List[Dict[str, object]]:
    """可选：使用博查（Bocha）Web Search API 检索并过滤权威古籍白名单站点。"""
    api_key = (os.environ.get("TCM_BOCHA_API_KEY") or "").strip()
    if not api_key or not queries:
        return []
    site_clause = " OR ".join(f"site:{d}" for d in TRUSTED_DOMAINS[:5])
    body = {
        "query": f"{queries[0]} 原文 ({site_clause})",
        "summary": True,
        "count": max(6, max_sources + 2),
    }
    data = _http_post_json(
        "https://api.bochaai.com/v1/web-search",
        body,
        {"Authorization": f"Bearer {api_key}"},
        timeout=timeout,
    )
    pages = (((data.get("data") or {}).get("webPages") or {}).get("value")) or []
    fetched_at = _now_iso()
    out: List[Dict[str, object]] = []
    for item in pages:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        host = urllib.parse.urlsplit(url).hostname or ""
        if not any(host == d or host.endswith("." + d) for d in TRUSTED_DOMAINS):
            continue
        raw = str(item.get("summary") or item.get("snippet") or "").strip()
        excerpt, hit_cnt = _extract_best_excerpt(raw, anchors, max_chars=300)
        if not excerpt or hit_cnt <= 0:
            continue
        out.append({
            "site": str(item.get("siteName") or host).strip(),
            "domain": host,
            "title": str(item.get("name") or host).strip(),
            "quote": excerpt,
            "url": url,
            "fetched_at": fetched_at,
            "source_grade": "权威古籍源",
        })
        if len(out) >= max_sources:
            break
    return out


def _active_providers() -> List[str]:
    mode = (CONFIG.web_search.provider or "auto").strip().lower()
    if mode in {"none", "off", "disabled"} or not CONFIG.web_search.enabled:
        return []
    if mode == "wikisource":
        return ["wikisource"]
    if mode == "tavily":
        return ["tavily", "wikisource"]
    if mode == "bocha":
        return ["bocha", "wikisource"]
    # auto：优先中文维基文库（稳定干净纯古籍），如有配置搜索 API Key 再补充白名单来源
    providers = ["wikisource"]
    if (os.environ.get("TCM_TAVILY_API_KEY") or os.environ.get("TCM_WEB_SEARCH_API_KEY") or "").strip():
        providers.append("tavily")
    if (os.environ.get("TCM_BOCHA_API_KEY") or "").strip():
        providers.append("bocha")
    return providers


def _clean_web_citations(text: str, upper: int) -> Tuple[str, List[int]]:
    cited: List[int] = []

    def _keep(m: re.Match) -> str:
        n = int(m.group(1))
        if 1 <= n <= upper:
            if n not in cited:
                cited.append(n)
            return f"[W{n}]"
        return ""

    cleaned = _W_CITE_RE.sub(_keep, str(text or "")).strip()
    return cleaned, cited


def _extractive_web_text(sources: List[dict]) -> str:
    lines = ["以下为外部权威中医古籍文献中检索到的相关原文摘录（非当前已识别知识库内容）："]
    for src in sources:
        lines.append(f"[W{src['index']}] {src['site']} · 《{src['title']}》：{src['quote']}")
    return "\n".join(lines)


def web_supplement_answer(question: str, *,
                          search_query: str = "",
                          local_status: str = "",
                          force_refresh: bool = False) -> Dict[str, object]:
    """外部权威中医古籍检索补充主入口。"""
    t0 = time.time()
    q = str(question or "").strip()
    effective_q = str(search_query or q).strip()
    if not effective_q:
        return {
            "status": "no_source",
            "text": "问题为空，未执行外部古籍检索。",
            "sources": [],
            "cached": False,
            "provider": "none",
            "elapsed": 0.0,
            "note": "空问题",
            "disclaimer": DISCLAIMER,
        }

    # ① 安全红线前置：越界诊疗问题一律禁止联网
    if is_out_of_scope(q) or (search_query and is_out_of_scope(search_query)):
        return {
            "status": "blocked",
            "text": out_of_scope_note(),
            "sources": [],
            "cached": False,
            "provider": "boundary",
            "elapsed": round(time.time() - t0, 2),
            "note": "涉及个人诊疗 / 用药剂量 / 疗效建议，已拦截外部联网检索",
            "disclaimer": DISCLAIMER,
        }

    providers = _active_providers()
    if not providers:
        return {
            "status": "disabled",
            "text": "外部古籍检索补充未启用。",
            "sources": [],
            "cached": False,
            "provider": "none",
            "elapsed": round(time.time() - t0, 2),
            "note": "WEB_SEARCH_ENABLED 未开启",
            "disclaimer": DISCLAIMER,
        }

    provider_sig = "+".join(providers)
    ckey = _cache_key(effective_q, provider_sig)
    if not force_refresh:
        cached = _read_cache(ckey, allow_expired=False)
        if cached is not None:
            return {
                **cached,
                "cached": True,
                "elapsed": round(time.time() - t0, 2),
                "note": cached.get("note") or "命中外部古籍文献缓存（独立缓存库，未写入本库）",
            }

    queries, anchors = build_web_queries(effective_q)
    max_sources = max(1, int(CONFIG.web_search.max_sources))
    timeout = float(CONFIG.web_search.timeout)

    raw_sources: List[Dict[str, object]] = []
    errors: List[str] = []
    used_providers: List[str] = []
    seen_urls = set()

    for prov in providers:
        if len(raw_sources) >= max_sources:
            break
        need = max_sources - len(raw_sources)
        try:
            if prov == "wikisource":
                found = _search_wikisource(queries, anchors, max_sources=need, timeout=timeout)
            elif prov == "tavily":
                found = _search_tavily(queries, anchors, max_sources=need, timeout=timeout)
            elif prov == "bocha":
                found = _search_bocha(queries, anchors, max_sources=need, timeout=timeout)
            else:
                found = []
            if found:
                used_providers.append(prov)
            for item in found:
                u = str(item.get("url") or "")
                if u and u in seen_urls:
                    continue
                seen_urls.add(u)
                raw_sources.append(item)
                if len(raw_sources) >= max_sources:
                    break
        except Exception as exc:
            errors.append(f"{prov}:{type(exc).__name__}")
            logger.warning("外部古籍检索失败（%s）：%s", prov, type(exc).__name__)

    # 联网异常时优先回退历史缓存，保证比赛/弱网演示稳定性
    if not raw_sources and errors:
        stale = _read_cache(ckey, allow_expired=True)
        if stale is not None:
            return {
                **stale,
                "cached": True,
                "elapsed": round(time.time() - t0, 2),
                "note": "当前外部网络受限，已复用此前缓存的权威古籍原文",
            }
        return {
            "status": "error",
            "text": "外部古籍文献检索暂时不可用（网络受限或接口超时），已保留上方已识别知识库结果。",
            "sources": [],
            "cached": False,
            "provider": provider_sig,
            "elapsed": round(time.time() - t0, 2),
            "note": "外部检索失败：" + "，".join(errors),
            "disclaimer": DISCLAIMER,
        }

    if not raw_sources:
        res = {
            "status": "no_source",
            "text": "未在权威中医古籍文献源中检索到可直接核验的原文片段，暂不提供外部补充。",
            "sources": [],
            "cached": False,
            "provider": provider_sig,
            "search_queries": queries,
            "elapsed": round(time.time() - t0, 2),
            "note": "外部权威古籍源未检索到可核验原文（未采纳非古籍来源）",
            "disclaimer": DISCLAIMER,
        }
        _write_cache(ckey, effective_q, provider_sig, res)
        return res

    # 统一编排 [W1]..[Wn]
    indexed: List[Dict[str, object]] = []
    for idx, item in enumerate(raw_sources, start=1):
        indexed.append({**item, "index": idx, "cited": False})

    generated = None
    if llm_client.llm_available():
        msgs = prompt_mod.build_web_supplement_messages(q, indexed, local_status=local_status)
        generated = llm_client.chat_messages(msgs, temperature=0.15, max_tokens=700, timeout=min(45.0, float(CONFIG.llm.timeout)))

    if generated:
        if prompt_mod.INSUFFICIENT_EVIDENCE_MARK in generated:
            res = {
                "status": "no_source",
                "text": "已从外部古籍检索到相关条目，但原文不足以直接支持该问题，暂不作补充。",
                "sources": indexed,
                "cached": False,
                "provider": "+".join(used_providers) or provider_sig,
                "search_queries": queries,
                "elapsed": round(time.time() - t0, 2),
                "note": "抓取到候选古籍条目但与问题直接支撑不足",
                "disclaimer": DISCLAIMER,
            }
            _write_cache(ckey, effective_q, provider_sig, res)
            return res
        cleaned, cited = _clean_web_citations(generated, len(indexed))
        if not cleaned:
            cleaned = _extractive_web_text(indexed)
            cited = [s["index"] for s in indexed]
            mode_note = "外部古籍原文摘录"
        else:
            mode_note = f"权威古籍原文补充（{CONFIG.llm.model} 闭卷归纳）"
        for s in indexed:
            s["cited"] = s["index"] in cited
    else:
        cleaned = _extractive_web_text(indexed)
        for s in indexed:
            s["cited"] = True
        mode_note = "权威古籍原文摘录（未调用模型归纳）"

    result = {
        "status": "ok",
        "text": cleaned,
        "sources": indexed,
        "cached": False,
        "provider": "+".join(used_providers) or provider_sig,
        "search_queries": queries,
        "elapsed": round(time.time() - t0, 2),
        "note": f"{mode_note} · 共 {len(indexed)} 条外部古籍原文（非本库识别内容）",
        "disclaimer": DISCLAIMER,
    }
    _write_cache(ckey, effective_q, provider_sig, result)
    return result
