"""从审定的组成、剂量和字符证据组装逐味记录，再同步正文表与图谱。"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from dataclasses import replace

from app.schemas import Entity, Triple, source_hash_of
from ocr.normalize import find_normalized_spans, normalize_text
from .formula_card_adapter import build_formula_extraction_from_records, derive_graph_from_records
from .formula_segments import _Stream, _starts
from .entry_regions import annotate
from .herb_match import describe
from .herb_slots import unknown_candidates
from .formula_rows import _SHARED, _PROCESSING
from .rule_scope import entry_id, equivalent, evidence, attribute_reviews


def _position(source):
    item = source["sources"][0]
    return item["block_ref"], item["block_raw_range"][0]


def _locate(stream, proof, value):
    """收窄模型给的长引文，原文不匹配或多解时不生成已确认的单元格。"""
    if not proof or not value:
        return None
    proof = list({(s["block_ref"], s["start"], s["end"]): s for s in proof}.values())
    text = "".join(s["quote"] for s in proof)
    if equivalent(text) == equivalent(value):
        left, right = 0, len(text)
    else:
        spans = find_normalized_spans(text, value)
        if len(spans) != 1:
            return None
        _, left, right = spans[0]
    parts = {p["block"].block_ref or p["block"].line_id: p for p in stream.parts}
    cursor, ranges = 0, []
    for s in proof:
        part = parts.get(s["block_ref"])
        if not part or part["block"].text[s["start"]:s["end"]] != s["quote"]:
            return None
        a, z = max(0, left-cursor), min(len(s["quote"]), right-cursor)
        cursor += len(s["quote"])
        if a >= z:
            continue
        indices = [i for i, (x, y, _) in enumerate(part["alignment"])
                   if x < s["start"]+z and y > s["start"]+a]
        if not indices:
            return None
        ranges.append((part["start"]+indices[0], part["start"]+indices[-1]+1))
    if not ranges:
        return None
    result = stream.source(ranges[0][0], ranges[-1][1])
    return result if equivalent(result["text"]) == equivalent(value) else None


def _field(source):
    return {"value": source["text"], "status": "已识别", "source": source}


def _pending(context, reason):
    return dict(value="待核", status="待核", shared=False, source=None,
                evidence_context=context, reason=reason)


def _audit(t, reason):
    return dict(reason=reason, page_id=t.page_id, line_id=t.line_id, quote=t.quote,
                bbox=t.bbox, entry_id=t.entry_id, source_hash=t.source_hash,
                relation=t.relation, tail=t.tail, evidence=t.relation_evidence)


def _addition_processing(stream, row):
    # 条件加味投影只有组成/剂量边，炮制不在三元组内。仅取末味紧邻的同列原文。
    if row.get('processing') or row.get('role') != 'addition':
        return
    dose = row.get('dose') or {}
    if dose.get('status') != '已识别' or not dose.get('source'):
        return
    a,b = dose['source']['normalized_range']
    h = row['herb']['source']['normalized_range'][1]
    if h > a or stream.norm[h:a] not in ('', '各', '俱'):
        return
    part = next((p for p in stream.parts if p['start'] <= h < b < p['end']), None)
    if not part:
        return
    proc = _PROCESSING.match(stream.norm, b, part['end'])
    if proc and (proc.end() == part['end'] or stream.norm[proc.end()] in '，。、；若如'):
        src = stream.source(*proc.span(1))
        row['processing'] = dict(value=src['text'], source=src)


def _sync_addition_flags(stream, rows):
    # 加味边只传量值。仅回填已绑定同一量、同一条件、同一方的共用标志。
    # 不改变任何药名、量值或分组成员。
    by_source = defaultdict(list)
    for row in rows:
        dose = row.get('dose') or {}
        condition = (row.get('condition') or {}).get('source')
        if (row.get('role') != 'addition' or dose.get('status') != '已识别'
                or not condition or not dose.get('source')):
            continue
        by_source[tuple(condition['normalized_range']), tuple(dose['source']['normalized_range'])].append(row)
    for (_, (a,b)), linked in by_source.items():
        if len(linked) < 2:
            continue
        last = max(r['herb']['source']['normalized_range'][1] for r in linked)
        if last < a and _SHARED.fullmatch(stream.norm[last:a]):
            for r in linked:
                r['dose'].update(shared=True, shared_evidence=stream.source(last,b))


def _project_current(blocks, extraction, triples, unresolved):
    """表中保留原有多块、夹注、炮制和待核信息。确认关系必须来自二审后的结果。"""
    stream = _Stream(blocks)
    by_line = {b.line_id: b for b in blocks}
    groups, seeds, anonymous = {}, {}, []
    blocked = set()
    for issue in unresolved:
        item = issue.get("rejected_item") or {}
        if item.get("relation") == "组成" or item.get("type") == "药材":
            proof = item.get("relation_evidence") or item.get("evidence") or []
            if proof:
                blocked.add((item.get("entry_id"), (proof[0].get("block_ref"), proof[0].get("start"))))
    for f in extraction["formulas"]:
        name = f.get("name")
        if not name:
            anonymous.append(f)
            continue
        f["entry_id"] = eid = entry_id(name["text"], evidence(name, by_line))
        groups[eid] = f
        for row in f["rows"]:
            src = row["herb"].get("source")
            if src:
                seeds[eid, _position(src)] = row
        f["rows"] = []

    # 剂量只连接到同方、同条件、同一次出现的药材。
    doses = defaultdict(list)
    compositions = []
    keep = []
    for t in triples:
        if t.relation == "组成" and t.entry_id:
            compositions.append(t)
        elif t.relation == "剂量" and t.entry_id and t.subject_evidence:
            h = _locate(stream, t.subject_evidence, t.head)
            if h:
                doses[t.entry_id, _position(h), t.qualifier].append(t)
            else:
                unresolved.append(_audit(t, "剂量的药名位置不明确"))
        else:
            keep.append(t)

    for t in compositions:
        herb = _locate(stream, t.relation_evidence, t.tail)
        title = _locate(stream, t.subject_evidence, t.head)
        if not herb or not title or herb["normalized_range"][0] < title["normalized_range"][1]:
            unresolved.append(_audit(t, "方题或药味证据不完整，待核"))
            continue
        eid, pos = t.entry_id, _position(herb)
        if eid not in groups:
            groups[eid] = dict(entry_id=eid, page_id=stream.page_id, name_status="有名方",
                name_field=_field(title), name=title, start_cue=title, continuation="未见续页迹象",
                composition=herb, context=title, rows=[])
        f = groups[eid]
        original = seeds.pop((eid, pos), None)
        row = deepcopy(original) if original and equivalent(original["herb"]["source"]["text"]) == equivalent(t.tail) else {}
        row.setdefault("herb", _field(herb))
        row.setdefault("processing", None)
        row["occurrence_id"] = "occ-" + source_hash_of(eid, *pos, t.qualifier)
        row["role"] = "addition" if t.qualifier or t.subject_rule == "fixed_addition" else "base"
        if t.qualifier:
            cond = _locate(stream, t.condition_evidence, t.qualifier)
            if not cond:
                # 允许限定词含标签，但表中必须有可定位的实际条件。
                unresolved.append(_audit(t, "加味条件无法逐字定位"))
                continue
            row["condition"] = _field(cond)
        linked = doses.pop((eid, pos, t.qualifier), [])
        # 置信度为零的旧文本块没有分值。已知低分的方题、药名不进入确定图谱。
        uncertain = [field for field in (f["name_field"], row["herb"]) if field["status"] == "待核"]
        if any(0 < by_line[s["line_id"]].conf < .7 for field in uncertain
               for s in field["source"]["sources"]):
            unresolved.append(_audit(t, "方题或药名置信度低，归属待核"))
            row["dose"] = _pending(herb, "药名或归属待核")
            f["rows"].append(row)
            continue
        current = row.get("dose") or {}
        if len({equivalent(d.tail) for d in linked}) > 1:
            for d in linked:
                unresolved.append(_audit(d, "同一药味剂量冲突"))
            row["dose"] = _pending(herb, "同一药味剂量冲突")
        elif linked:
            d = linked[0]
            dose = _locate(stream, d.relation_evidence, d.tail)
            if current.get("status") == "已识别" and equivalent(current["value"]) == equivalent(d.tail):
                keep.append(d)
            elif dose and not (current.get("source") and current.get("status") == "待核"):
                shared = bool(_SHARED.match("".join(s["quote"] for s in d.relation_evidence)))
                row["dose"] = dict(_field(dose), shared=shared)
                keep.append(d)
            else:
                unresolved.append(_audit(d, "剂量文字或位置待核"))
                row["dose"] = current if current.get("status") == "待核" else _pending(herb, "剂量文字待核")
        elif current.get("status") not in {"原文未载", "待核"}:
            row["dose"] = _pending(herb, "缺少可确认的剂量关系")
        _addition_processing(stream, row)
        f["rows"].append(row)
        keep.append(t)

    for unlinked in doses.values():
        for d in unlinked:
            unresolved.append(_audit(d, "缺少同一方剂的组成证据"))
    # 未确认药名不可变成确定关系，也不应无声消失。
    for (eid, pos), row in seeds.items():
        if row["herb"]["status"] == "待核" and (eid, pos) not in blocked:
            row["occurrence_id"] = "occ-" + source_hash_of(eid, *pos)
            row.setdefault("role", "base")
            groups[eid]["rows"].append(row)

    result = list(anonymous)
    for f in groups.values():
        if not f["rows"]:
            continue
        f["rows"].sort(key=lambda r: r["herb"]["source"]["normalized_range"][0])
        _sync_addition_flags(stream, f["rows"])
        sources = [r[k]["source"] for r in f["rows"] for k in ("herb", "dose", "processing", "condition")
                   if (r.get(k) or {}).get("source")]
        a = min(s["normalized_range"][0] for s in sources)
        z = max(s["normalized_range"][1] for s in sources)
        f["composition"] = stream.source(min(a, f["composition"]["normalized_range"][0]),
                                         max(z, f["composition"]["normalized_range"][1]))
        f["context"] = stream.source(f["start_cue"]["normalized_range"][0], f["composition"]["normalized_range"][1])
        result.append(f)
    extraction["formulas"] = sorted(result, key=lambda f: (f.get("start_cue") or {}).get("normalized_range", [0])[0])
    return keep


def _retain_entries(ocr, formulas, entities, triples, unresolved):
    """可靠题名独立成条。没有药味时只提供原文和解析状态，不产生药材事实。"""
    stream = _Stream(ocr.blocks)
    by_line = {b.line_id: b for b in ocr.blocks}
    indexed = {f.get("entry_id"): f for f in formulas}
    for start in _starts(stream):
        title = stream.source(start["start"], start["end"])
        if not start["name_norm"]:
            for f in formulas:
                if not f.get("name") and _position(f["start_cue"]) == _position(title):
                    eid = entry_id("", evidence(title, by_line))
                    f.update(entry_id=eid, entry_status="无名方")
                    for row in f["rows"]:
                        row["occurrence_id"] = "occ-" + source_hash_of(eid, *_position(row["herb"]["source"]))
            continue
        proof = evidence(title, by_line)
        eid = entry_id(title["text"], proof)
        f = indexed.get(eid)
        b = by_line[proof[0]["line_id"]]
        uncertain = any(0 < by_line[x["line_id"]].conf < .7 or
                        x["mapping_precision"] not in ("exact", "aligned") for x in title["sources"])
        if uncertain or f and f["name_field"]["status"] == "待核":
            if f:
                f["entry_status"] = "待核"
            continue
        if not f:
            f = dict(entry_id=eid, page_id=ocr.page_id, name_status="有名方", name=title,
                     name_field=_field(title), start_cue=title, context=title, rows=[],
                     composition=stream.source(start["end"], start["end"]), continuation="未见续页迹象")
            formulas.append(f)
        f["entry_status"] = "已确认"
        f["title_decision"] = dict(kind="已确认新方题", reason=start["reason"],
                                   dictionary=start["dictionary"], source=title)
        f["attributes"] = [dict(kind=t.relation, value=t.tail, evidence=t.relation_evidence)
                           for t in triples if t.entry_id == eid and t.relation in ("主治", "功效")]
        if not any(e.type == "方剂" and e.entry_id == eid for e in entities):
            name = title["text_norm"]
            entities[:] = [e for e in entities if not (
                e.type == "方剂" and not e.entry_id and e.line_id == b.line_id and
                equivalent(e.name) == equivalent(name))]
            entities.append(Entity(page_id=b.page_id, line_id=b.line_id, block_ref=b.block_ref,
                bbox=b.bbox, source_hash=b.source_hash, quote=b.text, evidence=proof,
                name=name, value=name, type="方剂", entry_id=eid, is_demo=ocr.is_demo, extractor="rules"))
    formulas.sort(key=lambda f: f["start_cue"]["normalized_range"][0])
    for f in formulas:
        for row in f["rows"]:
            row["herb"]["match"] = describe(row["herb"])
    annotate(stream, formulas)
    for f in formulas:
        if f.get("entry_status") != "已确认":
            continue
        unresolved.extend(dict(item, page_id=ocr.page_id) for item in attribute_reviews(stream, f))
        pending = list(unknown_candidates(stream, f))
        for row in f['rows']:
            src = row.pop('ambiguous_processing', None)
            if src:
                loc = src['sources'][0]
                pending.append(dict(kind='炮制归属待核', entry_id=f['entry_id'], source=src,
                                    line_id=loc['line_id'], block_ref=loc['block_ref'], page_id=ocr.page_id,
                                    quote=src['text'], reason='缺少轨道，量后炮制与后味前缀均可能'))
        unresolved.extend(pending)
        if f["rows"]:
            f["parse_status"] = ("药味部分待核" if pending or f.get("unparsed_composition") or any(
                r["herb"]["status"] == "待核" or r["dose"]["status"] == "待核" for r in f["rows"])
                else "药味解析完成")
            continue
        passage = f["entry_source"]
        f["context"] = passage
        if f.get("unparsed_composition"):
            f.update(parse_status="配伍原文待解析", composition=f["unparsed_composition"],
                     parse_reason="原文有配伍结构，未识别到可靠药味")
        elif passage["normalized_range"][1] == len(stream.norm) and not any(
                r["kind"] in ("服法", "制法", "条件加减", "医家评注") for r in f["semantic_regions"]):
            f.update(parse_status="疑似续页", continuation="可能续页", parse_reason="页尾尚无可靠配伍")
        else:
            f.update(parse_status="未发现可靠配伍", parse_reason="本条没有可确认的药味行")
        src = f["start_cue"]["sources"][0]
        unresolved.append(dict(kind="配伍待核", entry_id=f["entry_id"], line_id=src["line_id"],
                               block_ref=src["block_ref"], page_id=ocr.page_id, quote=src["text"],
                               source=f["start_cue"], passage=passage, reason=f["parse_reason"]))


def reconcile_formulas(ocr, extraction, meta, entities, triples, unresolved, prior):
    """在当前页二审之后才加入前页锚点，不把前页原文发送给单页复核模型。"""
    from .rule_continuation import rule_continuation_records
    triples = _project_current(ocr.blocks, extraction, triples, unresolved)
    if meta.get("mode") == "rules":
        _retain_entries(ocr, extraction["formulas"], entities, triples, unresolved)
    formulas, herbs, audit = rule_continuation_records(ocr.blocks, prior)
    unresolved.extend(audit)
    if herbs:
        current = build_formula_extraction_from_records(ocr.page_id, formulas, herbs, ocr.blocks)
        prefix = current["formulas"]
        for f in prefix:
            f["context"] = f["composition"]
        extraction["formulas"] = prefix + extraction["formulas"]
        added, links = derive_graph_from_records(formulas, herbs, is_demo=ocr.is_demo)
        # 只解除已经由同处证据补齐的“没有主体”记录。
        resolved = {(ev["line_id"], t.relation, equivalent(t.tail)) for t in links for ev in t.relation_evidence}
        unresolved[:] = [u for u in unresolved
            if not ("没有主体" in u.get("reason", "") and
                    (u.get("line_id"), u.get("relation"), equivalent(u.get("tail", ""))) in resolved)]
        located = {(e.line_id, e.type, equivalent(e.name)) for e in added if e.page_id == ocr.page_id}
        entities[:] = [e for e in entities if e.entry_id or (e.line_id, e.type, equivalent(e.name)) not in located]
        entities.extend(replace(e, page_id=ocr.page_id, extractor="rule_continuation") for e in added)
        triples.extend(replace(t, subject_rule="rule_continuation") for t in links)
        meta["continuation_sources"] = [
            dict(prior_page_id=f.evidence.page_id, prior_block_ref=f.evidence.block_ref,
                 entry_id=f.entry_id, formula_name=f.formula_name) for f in formulas]
    return triples


def sync_small_column_doses(ocr, extraction, entities, triples):
    """仅回填已通过夹注模块验收、有独立原文块的剂量。"""
    by_line = {b.line_id: b for b in ocr.blocks}
    by_ref = {b.block_ref: b for b in ocr.blocks}
    for f in extraction["formulas"]:
        eid = f.get("entry_id")
        for row in f["rows"]:
            dose = row.get("dose") or {}
            marker = row.get("small_column_evidence")
            if not eid or not marker or dose.get("status") != "已识别" or row["herb"].get("status") != "已识别":
                continue
            block = by_ref.get(marker.get("right"))
            src = next((s for s in (dose.get("source") or {}).get("sources", [])
                        if block and s.get("block_ref") == block.block_ref), None)
            if not src or not src.get("block_raw_range"):
                continue
            a, z = src["block_raw_range"]
            if not (0 <= a < z <= len(block.text)) or equivalent(block.text[a:z]) != equivalent(dose["value"]):
                continue
            herb = row["herb"]
            label = normalize_text(herb["value"])
            condition = row.get("condition") or {}
            if any(t.entry_id == eid and t.relation == "剂量" and equivalent(t.head) == equivalent(label)
                   and t.qualifier == condition.get("value", "") for t in triples):
                continue
            loc = dict(page_id=ocr.page_id, block_ref=block.block_ref, line_id=block.line_id,
                       quote=block.text[a:z], start=a, end=z, bbox=block.bbox, source_hash=block.source_hash)
            common = dict(page_id=ocr.page_id, line_id=block.line_id, quote=loc["quote"], bbox=block.bbox,
                          entry_id=eid, source_hash=block.source_hash, is_demo=ocr.is_demo)
            value = normalize_text(loc["quote"])
            entities.append(Entity(**common, name=value, type="剂量", value=loc["quote"],
                                   block_ref=block.block_ref, evidence=[loc], extractor="small_column"))
            triples.append(Triple(**common, head=label, tail=value, relation="剂量", subject_rule="small_column",
                           evidence_refs=[block.block_ref], subject_evidence=evidence(herb["source"], by_line),
                           qualifier=condition.get("value", ""), relation_evidence=[loc],
                           condition_evidence=evidence(condition["source"], by_line) if condition.get("source") else []))


def add_local_suspects(blocks, extraction, meta):
    """将低置信药味和疑似量词错误交给现有校勘面板，不自动改写 OCR。"""
    by_ref = {b.block_ref: b for b in blocks}
    suspects = list(meta.get("ocr_suspects", []))
    seen = {(s["block_ref"], s.get("start"), s.get("end")) for s in suspects}
    for f in extraction["formulas"]:
        for row in f["rows"]:
            for key, label in [("name_field", "方题"), ("herb", "药名"), ("dose", "剂量")]:
                field = (f if key == "name_field" else row).get(key) or {}
                if field.get("status") != "待核":
                    continue
                source = field.get("source") or row["herb"].get("source") or {}
                for s in source.get("sources", []):
                    block = by_ref.get(s["block_ref"])
                    if not block or len(suspects) >= 8:
                        continue
                    if not s.get("block_raw_range"):
                        continue
                    a, z = s["block_raw_range"]
                    if not 0 <= a < z <= len(block.text) or (block.block_ref, a, z) in seen:
                        continue
                    if not field.get("source") and not (0 < block.conf < .9 or "各" in block.text[z:z+3]):
                        continue
                    seen.add((block.block_ref, a, z))
                    suspects.append(dict(block_ref=block.block_ref, start=a, end=z, kind="field_conflict",
                        quote=block.text[a:z], suggested_text="", reason=f"{label}待核，请对照原图及夹注。"))
    if suspects:
        meta["ocr_suspects"] = suspects
