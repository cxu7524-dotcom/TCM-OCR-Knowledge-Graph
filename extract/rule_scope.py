"""以方题出现位置绑定规则结果。字符坐标始终回指 OCR 原文。"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

from app.schemas import Entity, Triple, source_hash_of
from ocr.normalize import find_normalized_spans, normalize_text
from .formula_segments import EQUIV, _FOLD, addition_start
from .entry_regions import PREP, body_start, content_end
from .attribute_regions import regions
from .schema import DISEASES, PROCESSING_TERMS

_EQ = str.maketrans(EQUIV)


def equivalent(text):
    return normalize_text(text).translate(_FOLD)


def evidence(source, block_map):
    result = []
    for s in source["sources"]:
        b = block_map[s["line_id"]]
        start, end = s["block_raw_range"]
        result.append(dict(page_id=b.page_id, block_ref=s["block_ref"], line_id=b.line_id,
                           quote=b.text[start:end], start=start, end=end, bbox=list(b.bbox),
                           source_hash=b.source_hash))
    return result


def entry_id(name, proof):
    return "entry-" + source_hash_of(proof[0]["page_id"], normalize_text(name),
        *(f"{s['block_ref']}:{s['start']}:{s['end']}" for s in proof))


def _alternatives(words):
    return "|".join(map(re.escape, sorted(set(words), key=lambda s: (-len(s), s))))


# 长词优先。无标点处只切分有词表或部位、症状结构支持的短语。
_SYMPTOM = re.compile(
    r"(?:手足|四肢|遍身|肢体|腰膝|胸膈|腹中|心下|头目|筋骨|关节|骨节|言语|语言)"
    r"(?:关节|骨节|筋骨)?(?:屈伸不利|疼痛|酸痛|重痛|冷痛|麻木|[頑顽]麻|[癱瘫][瘓痪]|"
    r"拘挛|[蹇謇]涩|不实|肿痛|浮肿|无力|[痛冷热])"
    r"|(?:风|寒|湿|暑|热|燥|邪|中)气(?:攻注|不运|不足|上逆|下陷|不和)"
    r"|(?:风|寒|湿|暑|热|燥|邪)伤(?:元气|正气|气血|津液)"
    r"|(?:脉|脈)[虚浮沉迟数洪细微弱滑涩弦紧大缓小有力无]{1,7}"
    r"|(?:伤寒|中风|寒邪|风寒)(?:直中|入|犯)(?:少阴|太阴|厥阴|太阳|少阳|阳明|[肝心脾肺肾])"
    r"|(?:不|无|多|少|自|盗|出)(?:汗|渴|眠|寐|食|语|利)"
    r"|(?:口|咽|舌)(?:干|苦|渴|燥|失滋味)|[气氣](?:短|急|喘)|(?:病久|久病)不食"
    r"|[寒热]多而[呕吐]|倦怠|发热|恶寒|头疼|心烦|"+_alternatives(map(equivalent, DISEASES)))
_SEP = re.compile(r"[^、，,；;。\s]+")


_JOIN = re.compile(r'或有|兼有|以及|並有|并有|[或兼及與与]')
_SITE = r'(?:[两双左右上下前后遍全]?[目耳手足膝腿肩肢身胸腹腰]|面目|肌肤|表里|口中|咽喉|耳目|头面|口鼻|心胸|腰背|[口舌面牙齿咽喉鼻头])'
_SIGN = re.compile(
    _SITE + r'(?:[青黄赤白黑紫红暗萎枯干燥冷凉寒热痛肿痒涩麻弱臭和沉重裂破動动摇]{1,3}|'
    r'不[利通和安寧宁]|[甲皮]?[错錯裂落])(?:甚|不止|难忍|不可忍)?'
    r'|[光晦淡深浅青红赤紫黑白黄][青红赤紫黑白黄]色'
    r'|[气声言神色形][少短弱微疲虚][气声言神色形][少短弱微疲虚]'
    r'|(?:内|外|中)有[冷热寒湿风瘀乾干痰脓]?[水气血痰脓毒火热]'
    r'|(?:[一二三四五六七八九十][寒热劳勞伤虚实损毒气风]){2}'
    r'|[太少厥阳阴][阴阳明]证|[但常唯惟]欲[寐眠食吐饮呕睡]'
    r'|[寒风湿暑燥热][寒风湿暑燥热]|[吐呕][泻利]|[疮疔疽痈疹肿][疮疔疽痈疹肿](?:疼痛|肿痛)(?:不可忍|不止)?')
_ONSET = re.compile(r'[諸诸]般(?=.{2})|[内外][有脓血痰](?=.{2})|(?:肌肤|表里|[两双][目耳手足])(?=.{2})')
_JOINED = re.compile(r'^(?:不|未|无|更|甚|大|欲|难|如|而|之|有|者|时|時|则|至|每|日|夜|俱|皆|及|或|兼|[一二三四五六七八九十]+[年月日天时])')
_MAX_PHRASE = 36


def _anchors(s):
    """词表与部位体征竞争同一位置时用最长项，禁止把程度和否定单独拆出。"""
    hits = []
    i = 0
    while i < len(s):
        end = max((m.end() for p in (_SIGN, _SYMPTOM) if (m := p.match(s, i))), default=i)
        if end == i:
            i += 1
            continue
        hits.append((i, end))
        i = end
    return hits


def _cuts(s):
    hits = _anchors(s)
    boundaries = {}
    # “或轻或重”内部无独立病名。量词应保留在它所限定的后项中。
    paired = [m.span() for m in re.finditer(r"或.或.", s)]
    quantifiers = [m.span() for m in re.finditer(r"一切|各种|诸般|諸般", s) if len(s)-m.end() >= 2]
    for a,b in quantifiers:
        if a >= 2 and s[a-1] not in "或兼及与與":
            boundaries[a] = a
    # 连词仅在两侧均有完整短语、至少一侧有病证证据时才能分隔。
    for m in _JOIN.finditer(s):
        a, b = m.span()
        if a >= 2 and len(s)-b >= 2 and any(y == a or x == b for x,y in hits):
            boundaries[a] = b
    # 连续症状或明确后项可以指示前项的结束。修饰词和单字间隙均先保留。
    dense = len(hits) >= 2 and sum(y-x for x,y in hits) >= .55*len(s)
    for i,(a,b) in enumerate(hits):
        prev = hits[i-1][1] if i else 0
        following = hits[i+1][0] if i+1 < len(hits) else len(s)
        if a and (dense or (b == len(s) and b-a >= 4) or (a == prev and i and b-a >= 2)) and (
                a == prev or a-prev >= 2 and not _JOINED.match(s[prev:a])):
            boundaries[a] = a
        if dense and following-b >= 2 and not _JOINED.match(s[b:following]):
            boundaries[b] = b
    for m in _ONSET.finditer(s):
        if m.start() >= 2 and not any(u < m.start() < v for u,v in hits):
            boundaries[m.start()] = m.start()
    # 相同部位反复领起的并列描述，不从部位内断开。
    for m in re.finditer(r'[牙齿耳目口鼻咽喉手足头面腰腹]', s):
        i = m.start()
        if i >= 2 and m[0] == s[0] and len(s)-i >= 2 and s[i-1] not in '两双左右上下':
            boundaries[i] = i
    last = 0
    for a,b in sorted(boundaries.items()):
        if any(x <= a < y for x,y in paired) or any(x < a <= y for x,y in quantifiers):
            continue
        if a-last >= 2 and len(s)-b >= 2:
            yield last, a
            last = b
    if len(s)-last >= 2:
        yield last,len(s)


def _phrases(text):
    for chunk in _SEP.finditer(text):
        folded = chunk[0].translate(_FOLD)
        for a,b in _cuts(folded):
            if a == 0 and folded[a:b] in ("男女","男婦","男妇","小儿","小兒") and b < len(folded):
                continue
            yield chunk.start()+a, chunk.start()+b


def _unsafe(value):
    return len(value) > _MAX_PHRASE or value.endswith(("不","與","与","而","則","则"))


def attribute_reviews(stream, formula):
    """待核与配伍解析状态相互独立。已保留的长段也可提示复查其内部边界。"""
    for region in formula.get("attribute_regions", ()):
        if region["kind"] != "主治":
            continue
        a,b = region["source"]["normalized_range"]
        literal = region["subtype"] in ("脉象", "病程与状态")
        for x,y in ([(0,b-a)] if literal else _phrases(stream.norm[a:b])):
            value = stream.norm[a+x:a+y]
            if _unsafe(value):
                reason = "句段过长或尾部不完整，暂不发布"
            elif (not literal and len(value) >= 7 and not _SYMPTOM.fullmatch(equivalent(value))
                  and not _SIGN.fullmatch(equivalent(value))):
                reason = "缺少可靠内部短语边界，保留原句待核"
            else:
                continue
            src = stream.source(a+x, a+y)
            loc = src["sources"][0]
            yield dict(kind="属性待核", entry_id=formula["entry_id"], source=src, attribute_type="主治",
                       line_id=loc["line_id"], block_ref=loc["block_ref"], quote=src["text"], reason=reason)


def _attributes(stream, entries, groups, block_map, is_demo, bounds, singles):
    first_herb = {g["name"]["normalized_range"][0]: g["composition"]["normalized_range"][0]
                  for g in groups if g.get("name")}
    for n, title in enumerate(entries):
        a, b = title["normalized_range"]
        begin = body_start(stream, b)
        end = entries[n+1]["normalized_range"][0] if n+1 < len(entries) else len(stream.norm)
        title_ev = evidence(title, block_map)
        name = normalize_text(title["text"]).translate(_EQ)
        entry = entry_id(title["text"], title_ev)
        for area in regions(stream, begin, end, first_herb.get(a)):
            loc, kind = area.start, area.kind
            if kind not in ('主治','功效'):
                continue
            content = stream.norm[loc:area.end]

            # 孤立单块且没有配伍佐证，或末字明显悬空时，不把残句拆成多条确定病证。
            # 仅当旧候选精确对应整段时沿用原主体规则与位置，不能放行截短的前缀。
            if (kind == "主治" and (a not in first_herb or _unsafe(content))
                    and not re.search(r"[、，,]", content)):
                src = stream.source(loc, area.end)["sources"]
                if len(src) == 1 and (entry, src[0]["line_id"], equivalent(content)) in singles:
                    bounds[entry].append((stream.raw_pos(loc), stream.raw_pos(area.end), kind))
                    continue
            if not _unsafe(content):
                bounds[entry].append((stream.raw_pos(loc), stream.raw_pos(area.end), kind))
            spans = (_phrases(content) if kind == "主治" and area.subtype not in ("脉象","病程与状态")
                     else [(0, len(content))])
            for start, finish in spans:
                value = content[start:finish]
                if _unsafe(value):
                    continue
                ev = evidence(stream.source(loc+start, loc+finish), block_map)
                block = block_map[ev[0]["line_id"]]
                yield Triple(page_id=block.page_id, line_id=block.line_id, bbox=list(block.bbox),
                    quote=block.text, source_hash=block.source_hash, head=name, relation=kind, tail=value,
                    subject_rule="same_line" if block.line_id == title_ev[0]["line_id"] else "carry",
                    evidence_refs=[s["block_ref"] for s in ev], is_demo=is_demo, entry_id=entry,
                    subject_evidence=title_ev, relation_evidence=ev)


def bind_page(stream, entries, groups, triples, is_demo):
    """在图谱去重之前，为每条方内组成、剂量、属性边分配同一方题身份。"""
    if not entries:
        return triples
    blocks = {p["block"].line_id: p["block"] for p in stream.parts}
    raw_start = {p["block"].line_id: p["raw_start"] for p in stream.parts}
    anchors, limits = [], []
    for title in entries:
        proof = evidence(title, blocks)
        anchors.append((title["sources"][0]["raw_range"][0], equivalent(title["text"]),
                        entry_id(title["text"], proof), proof))
        begin = body_start(stream, title["normalized_range"][1])
        stop = content_end(stream, begin, len(stream.norm))
        addition = addition_start(stream, begin, stop)
        base_end = stop if addition is None else addition
        prep = PREP.search(stream.norm, begin, base_end)
        limits.append((stream.raw_pos(begin), stream.raw_pos(stop),
                       stream.raw_pos(prep.start() if prep else base_end)))
    positions = [a[0] for a in anchors]
    names = {a[1] for a in anchors}

    def inside(proof, a, z):
        return bool(proof) and all(e["line_id"] in raw_start and
            a <= raw_start[e["line_id"]] + e["start"] < raw_start[e["line_id"]] + e["end"] <= z
            for e in proof)

    bounds = defaultdict(list)
    singles = set()
    for t in triples:
        if t.relation != "主治" or t.line_id not in blocks:
            continue
        spans = find_normalized_spans(blocks[t.line_id].text, t.tail)
        if len(spans) == 1:
            index = bisect_right(positions, raw_start[t.line_id]+spans[0][1]) - 1
            if index >= 0 and anchors[index][1] == equivalent(t.head):
                singles.add((anchors[index][2], t.line_id, equivalent(t.tail)))
    extra = list(_attributes(stream, entries, groups, blocks, is_demo, bounds, singles))
    covered = defaultdict(list)
    for item in extra:
        for ev in item.relation_evidence:
            covered[item.entry_id, ev["block_ref"]].append((ev["start"], ev["end"]))
    result = []
    for t in triples:
        for ev in t.subject_evidence + t.relation_evidence:
            block = blocks.get(ev["line_id"])
            if block:
                ev.update(page_id=block.page_id, source_hash=block.source_hash)
        if t.relation in {"主治", "功效", "禁忌"} and t.line_id in blocks and not t.relation_evidence:
            block = blocks[t.line_id]
            spans = find_normalized_spans(block.text, t.tail)
            if len(spans) == 1:
                raw, start, end = spans[0]
                t.relation_evidence = [dict(page_id=block.page_id, line_id=block.line_id,
                    block_ref=block.block_ref, bbox=list(block.bbox), source_hash=block.source_hash,
                    quote=raw, start=start, end=end)]
        target = t.subject_evidence if t.relation == "剂量" else t.relation_evidence
        if target:
            pos = raw_start.get(target[0]["line_id"], 0)+target[0]["start"]
        elif t.line_id in blocks:
            pos = raw_start[t.line_id] + len(blocks[t.line_id].text)
        else:
            result.append(t)
            continue
        index = bisect_right(positions, pos) - 1
        anchor = anchors[index] if index >= 0 else None
        if anchor:
            begin, stop, base_end = limits[index]
        if t.relation in {"组成", "剂量"} and target:
            if (not anchor or not inside(target, begin, base_end)
                    or t.relation == "剂量" and not inside(t.relation_evidence, begin, base_end)
                    or t.relation == "组成" and (not t.subject_evidence or equivalent(t.head) != anchor[1] or
                       t.subject_evidence[0]["block_ref"] != anchor[3][0]["block_ref"] or
                       t.subject_evidence[0]["start"] != anchor[3][0]["start"])):
                continue
        if t.relation in {"主治", "功效", "禁忌"} and equivalent(t.head) in names:
            if not anchor or not inside(target, begin, stop):
                continue
            if target and anchor[3][0]["block_ref"] == target[0]["block_ref"] and pos < anchor[0] + len(anchor[1]):
                continue
            if t.relation in {"主治", "功效"}:
                # 同方的其他属性不因某一处重扫而丢失。只在重叠位置采用更完整的跨列候选。
                if not any(k == t.relation and inside(target, x, y) for x,y,k in bounds[anchor[2]]):
                    continue
                if any(x < e["end"] and e["start"] < y for e in target
                       for x,y in covered[anchor[2], e["block_ref"]]):
                    continue
            if target and equivalent(t.head) != anchor[1]:
                t.head = normalize_text("".join(s["quote"] for s in anchor[3])).translate(_EQ)
        if anchor and (t.relation == "剂量" and target or equivalent(t.head) == anchor[1]):
            t.entry_id = anchor[2]
            if t.relation != "剂量":
                t.subject_evidence = anchor[3]
        result.append(t)
    return result + extra


def bind_entities(items, triples, blocks, attribute_lines=()):
    """补齐已定位的关系端点，保留未参与关系的候选实体。"""
    by_line = {(b.page_id, b.line_id): b for b in blocks if hasattr(b, "line_id")}
    endpoints = defaultdict(list)
    independent = {(t.page_id, t.line_id, t.relation, equivalent(t.tail)) for t in triples
                   if not t.entry_id and t.relation in ("主治", "功效")}
    verified_herbs = defaultdict(list)
    for t in triples:
        if not t.entry_id:
            continue
        kinds = {"组成": ("方剂", "药材"), "剂量": ("药材", "剂量"),
                 "主治": ("方剂", "主治"), "功效": ("方剂", "功效")}
        if t.relation not in kinds:
            continue
        for kind, name, locs in zip(kinds[t.relation], (t.head, t.tail), (t.subject_evidence, t.relation_evidence)):
            if not locs:
                continue
            if kind == "药材":
                for e in locs:
                    verified_herbs[e["block_ref"]].append((e["start"], e["end"]))
            key = (t.page_id, locs[0]["line_id"], kind, equivalent(name))
            def coordinates(proof):
                return [(s["block_ref"], s["start"], s["end"]) for s in proof]
            if not any(e == t.entry_id and coordinates(spans) == coordinates(locs)
                       for e, _, spans in endpoints[key]):
                endpoints[key].append((t.entry_id, name, locs))
    result = []
    located = defaultdict(list)
    for (pid, lid, kind, _), refs in endpoints.items():
        located[pid, lid, kind].extend(name for _, name, _ in refs)
    for item in items:
        key = (item.page_id, item.line_id, item.type, equivalent(item.name))
        matches = endpoints.pop(key, None)
        if matches:
            for eid, name, proof in matches:
                result.append(replace(item, name=name, entry_id=eid, evidence=proof))
            continue
        # 方内同一位置只发布由当前关系证据支持的属性，保留独立药材等其他主体的事实。
        if item.type in ("主治", "功效") and key[:2] in attribute_lines and key not in independent:
            continue
        known = located.get(key[:3], ())
        if item.type == "主治" and known and any(name in item.name or item.name in name for name in known):
            continue
        if item.extractor == "rules_dose_ctx" and any(item.name in name for name in known):
            continue
        if item.type == "方剂" and any(item.name.endswith(name) for name in known):
            continue
        # 独立药材在同一列的方题、方歌中可重复出现。逐处保留，不借用方条身份。
        if not item.evidence and item.type in {"药材", "剂量", "方剂"}:
            block = by_line[item.page_id, item.line_id]
            spans = find_normalized_spans(block.text, item.name)
            if spans:
                for raw, a, z in spans:
                    # 同一个物理位置服从已有关系端点。完整词中的较短片段、炮制残片不再单列。
                    if item.type == "药材" and any(
                        (x <= a and z <= y)
                        or (a < x and z == y and normalize_text(block.text[a:x]) in PROCESSING_TERMS)
                        or (item.extractor == "rules_dose_ctx"
                         and x < z and a < y)
                        for x, y in verified_herbs[block.block_ref]):
                        continue
                    proof = dict(page_id=item.page_id, line_id=item.line_id, block_ref=block.block_ref,
                                 quote=raw, start=a, end=z, source_hash=block.source_hash, bbox=list(block.bbox))
                    result.append(replace(item, evidence=[proof]))
                continue
        result.append(item)
    for (pid, lid, kind, _), refs in endpoints.items():
        b = by_line[(pid, lid)]
        for eid, name, proof in refs:
            result.append(Entity(page_id=pid, line_id=lid, quote=b.text, bbox=list(b.bbox),
                source_hash=b.source_hash, block_ref=b.block_ref, name=name, type=kind, value=name,
                extractor="rules", is_demo=triples[0].is_demo, entry_id=eid, evidence=proof))
    return result
