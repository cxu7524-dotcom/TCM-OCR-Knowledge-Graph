"""以方题出现位置绑定规则结果。字符坐标始终回指 OCR 原文。"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace

from app.schemas import Entity, Triple, source_hash_of
from ocr.normalize import find_normalized_spans, normalize_text
from .formula_segments import EQUIV, _FOLD, addition_start
from .entry_regions import PREP, body_start, content_end, unparsed_start
from .schema import DISEASES, EFFECT_WORDS, PROCESSING_TERMS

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
_EFFECT = re.compile(_alternatives(map(equivalent, EFFECT_WORDS)))
_LEAD = re.compile(r"(?:主治|專治|专治|兼治|又治|并治|並治|治|功效|功能|效用)[：:\s]*")
_END = re.compile(r"等[症證证]|(?:者)?(?:宜|当|當|先服|服之)|(?:水|酒)煎|每服|(?:右|上)(?:為|为)|[。；;]|論曰|论曰")
_SEP = re.compile(r"[^、，,；;。\s]+")


def _phrases(text, effect):
    """在高置信短语之间断开。无切分依据时保持连续原文。"""
    for chunk in _SEP.finditer(text):
        raw = chunk.group()
        offset = chunk.start()
        folded = raw.translate(_FOLD)
        hits = list((_EFFECT if effect else _SYMPTOM).finditer(folded))
        if len(hits) >= 2 and sum(len(m[0]) for m in hits) >= .55 * len(raw):
            last = 0
            for m in hits:
                gap = raw[last:m.start()].strip("与與及兼并並或而")
                if len(gap) >= 2 and gap not in ("男女", "男婦", "男妇", "小儿", "小兒", "一切"):
                    a = raw.find(gap, last)
                    yield offset+a, offset+a+len(gap)
                yield offset+m.start(), offset+m.end()
                last = m.end()
            suffix = raw[last:].strip("与與及兼并並或而者")
            if len(suffix) >= 2:
                a = raw.find(suffix, last)
                yield offset+a, offset+a+len(suffix)
        elif len(raw) >= 2:
            yield offset, chunk.end()


def _attributes(stream, entries, groups, block_map, is_demo):
    # 只处理方题与配伍之间的主治、功效。附论和药性沿用原有主体切换规则。
    first_herb = {g["name"]["normalized_range"][0]: g["composition"]["normalized_range"][0]
                  for g in groups if g.get("name")}
    for n, title in enumerate(entries):
        a, b = title["normalized_range"]
        b = body_start(stream, b)
        end = entries[n+1]["normalized_range"][0] if n+1 < len(entries) else len(stream.norm)
        limit = min(content_end(stream, b, end), first_herb.get(a, end), b+240)
        prep = PREP.search(stream.norm, b, limit)
        end = unparsed_start(stream, b, prep.start() if prep else limit)
        if b >= end:
            continue
        text = stream.norm[b:end]
        leaders = list(_LEAD.finditer(text))
        for i, m in enumerate(leaders):
            if m.start() > 0 and text[m.start()-1] in "不未难難禁所":
                continue
            right = leaders[i+1].start() if i+1 < len(leaders) else len(text)
            stop = _END.search(text, m.end(), right)
            if stop:
                right = stop.start()
            content = text[m.end():right]
            kind = "功效" if m[0].startswith(("功", "效")) else "主治"
            if not content or content.startswith(("之", "法", "验", "驗", "愈", "则", "則")):
                continue
            # 单行不完整残句不拆成多项，避免把说明文字补成症状。
            explicit = re.search(r"[、，,]", content)
            if not explicit and (content.endswith(("不", "與", "与", "而", "則", "则"))
                                 or a not in first_herb and not content.endswith("者")):
                continue
            loc = b+m.end()
            parts = list(_phrases(content, kind == "功效"))
            if not parts or (len(parts) == 1 and kind == "主治" and not explicit
                             and not stop and len(entries) == 1 and len(content) <= 20):
                continue
            title_ev = evidence(title, block_map)
            name = normalize_text(title["text"]).translate(_EQ)
            entry = entry_id(title["text"], title_ev)
            for start, finish in parts:
                value = content[start:finish]
                if len(value) > 36:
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

    extra = list(_attributes(stream, entries, groups, blocks, is_demo))
    replaced = {(t.entry_id, t.relation) for t in extra}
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
            if (anchor[2], t.relation) in replaced:
                continue
            if target and equivalent(t.head) != anchor[1]:
                t.head = normalize_text("".join(s["quote"] for s in anchor[3])).translate(_EQ)
        if anchor and (t.relation == "剂量" and target or equivalent(t.head) == anchor[1]):
            t.entry_id = anchor[2]
            if t.relation != "剂量":
                t.subject_evidence = anchor[3]
        result.append(t)
    return result + extra


def bind_entities(items, triples, blocks):
    """补齐已定位的关系端点，保留未参与关系的候选实体。"""
    by_line = {(b.page_id, b.line_id): b for b in blocks if hasattr(b, "line_id")}
    endpoints = defaultdict(list)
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
