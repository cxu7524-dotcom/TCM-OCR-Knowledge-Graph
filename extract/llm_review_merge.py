from __future__ import annotations

import copy
import json
from dataclasses import asdict, dataclass, field

from extract.formula_segments import extract_entry_scopes
from extract.llm_review import MAX_OCR_SUSPECTS, OCR_SUSPECT_KINDS, parse_review_output
from extract.llm_validate import located_name_spans, validate_candidates
from ocr.normalize import find_normalized_spans, normalize_text


@dataclass
class MergeResult:
    entities: list = field(default_factory=list)
    triples: list = field(default_factory=list)
    unresolved: list = field(default_factory=list)
    status: str = "failure"
    error: str = ""
    stats: dict = field(default_factory=dict)
    ocr_suspects: list = field(default_factory=list)


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str, separators=(",", ":"))


def _refs(item):
    refs = set(item.evidence_refs if hasattr(item, "evidence_refs") else [])
    if getattr(item, "block_ref", ""):
        refs.add(item.block_ref)
    for attr in ("evidence", "subject_evidence", "relation_evidence", "condition_evidence"):
        for e in getattr(item, attr, []) or []:
            if isinstance(e, dict) and e.get("block_ref"):
                refs.add(e["block_ref"])
    return refs


def merge_review_result(blocks, rule_entities, rule_triples, rule_skipped, review_call, *, is_demo=False, drop_uncertain_relations=False):
    blocks, original_entities, original_triples = list(blocks), list(rule_entities), list(rule_triples)
    skipped = copy.deepcopy(list(rule_skipped))
    stats = dict(rule_entities_in=len(original_entities), rule_triples_in=len(original_triples), entities_rejected=0,
                 relations_rejected=0, entities_added=0, relations_added=0, rejected_additions=0,
                 invalid_rejections=0, unresolved_count=len(skipped), ocr_suspects_count=0)
    def fallback(error):
        return MergeResult(copy.deepcopy(original_entities), copy.deepcopy(original_triples), copy.deepcopy(skipped),
                           "fallback", error, dict(stats, entities_rejected=0, relations_rejected=0, entities_added=0,
                                                  relations_added=0, rejected_additions=0, invalid_rejections=0,
                                                  unresolved_count=len(skipped), ocr_suspects_count=0), ocr_suspects=[])
    if not isinstance(review_call, dict) or review_call.get("error") or not isinstance(review_call.get("output"), dict):
        safe_errors = {"configuration", "authentication", "model_unavailable", "rate_limit", "server_error",
                       "http_error", "timeout", "connection_error", "invalid_response", "truncated",
                       "invalid_input", "client_error", "invalid_protocol"}
        error = review_call.get("error") if isinstance(review_call, dict) else None
        return fallback(error if isinstance(error, str) and error in safe_errors else
                        "review_failed" if error else "invalid_output")
    try:
        maps = review_call["id_to_original_index"]
        emap, rmap = maps["entities"], maps["relations"]
        for mapping, items in ((emap, original_entities), (rmap, original_triples)):
            if not isinstance(mapping, dict) or any(not isinstance(k, str) or type(v) is not int or v < 0 or v >= len(items) for k, v in mapping.items()) or len(set(mapping.values())) != len(mapping) or set(mapping.values()) != set(range(len(items))):
                return fallback("invalid_mapping")
        data = parse_review_output(json.dumps(review_call["output"], ensure_ascii=False), emap, rmap)
        if any(not hasattr(x, "validate") or x.validate() for x in original_entities + original_triples):
            return fallback("invalid_rule_results")
        targets = review_call["target_block_refs"]
        scopes = extract_entry_scopes(blocks)
        gate = validate_candidates(blocks, targets, {"output": {"entities": [], "relations": [], "unresolved": []}}, is_demo=is_demo, _scopes=scopes)
        if gate.status == "failure":
            return fallback("validation_gate_failed")
    except Exception:
        return fallback("invalid_protocol")
    by_ref = {b.block_ref: b for b in blocks}
    targets = set(targets)
    ordered = sorted(blocks, key=lambda b: (b.reading_order, b.line_id, b.block_ref))
    offsets, pos = {}, 0
    for b in ordered:
        offsets[b.block_ref] = pos
        pos += len(b.text)
    titles = []
    for entry in scopes["entries"]:
        positions = [offsets[s["block_ref"]] + s["block_raw_range"][0] for s in entry["sources"] if s["block_ref"] in offsets]
        if positions:
            titles.append((min(positions), normalize_text(entry["text"])))
    titles.sort()

    def locate(evidence):
        if not isinstance(evidence, list) or not evidence:
            raise ValueError("missing_evidence")
        result = []
        for ev in evidence:
            if not isinstance(ev, dict) or set(ev) not in ({"block_ref", "quote"}, {"block_ref", "quote", "start"}):
                raise ValueError("invalid_evidence")
            b = by_ref.get(ev["block_ref"])
            q = ev["quote"]
            if b is None or not isinstance(q, str) or not q.strip():
                raise ValueError("invalid_evidence")
            starts = [i for i in range(len(b.text)) if b.text.startswith(q, i)]
            start = ev.get("start")
            if start is None and len(starts) == 1:
                start = starts[0]
            if type(start) is not int or start not in starts:
                raise ValueError("invalid_quote_position")
            result.append(dict(page_id=b.page_id, line_id=b.line_id, block_ref=b.block_ref, bbox=list(b.bbox),
                               source_hash=b.source_hash, reading_order=b.reading_order, quote=q, start=start, end=start + len(q)))
        return result

    ocr_suspects = []
    try:
        seen = set()
        for item in data.get("ocr_suspects", []):
            try:
                loc = locate([{k: item[k] for k in ("block_ref", "quote", "start") if k in item}])[0]
                kind = item.get("kind")
                if loc["block_ref"] not in targets or kind not in OCR_SUSPECT_KINDS:
                    continue
                suggested_text = str(item.get("suggested_text") or "").strip()[:200]
                reason = str(item.get("reason") or "").strip()[:200]
                if kind in ("typo", "garbled") and suggested_text == loc["quote"]:
                    continue
                key = (loc["block_ref"], loc["start"], loc["end"], kind, suggested_text)
                if key in seen:
                    continue
                seen.add(key)
                block = by_ref[loc["block_ref"]]
                proposed = (block.text[:loc["start"]] + suggested_text + block.text[loc["end"]:]
                            if suggested_text and kind != "omission" else "")
                ocr_suspects.append({**loc, "kind": kind, "suggested_text": suggested_text,
                                     "proposed_block_text": proposed, "reason": reason})
            except (ValueError, TypeError, KeyError):
                continue
        ocr_suspects.sort(key=lambda x: (x["reading_order"], x["start"], x["end"], x["kind"], x["suggested_text"]))
        ocr_suspects = ocr_suspects[:MAX_OCR_SUSPECTS]
    except Exception:
        ocr_suspects = []
    stats["ocr_suspects_count"] = len(ocr_suspects)

    unresolved = skipped
    entities, triples = copy.deepcopy(original_entities), copy.deepcopy(original_triples)
    rejected_e, rejected_r, explicit_keep = set(), set(), set()
    def audit(reason, item, **kwargs):
        original = copy.deepcopy(asdict(item) if hasattr(item, "__dataclass_fields__") else item)
        proof = kwargs.get("evidence", [])
        verified = proof[0] if proof and all(k in proof[0] for k in ("start", "end", "source_hash")) else {}
        review = {"original_item": original, "rule_id": kwargs.get("rule_id", "")}
        record = dict(reason=reason, original_item=original, candidate_anchor={"review": review},
                      reason_detail=kwargs.get("detail", ""), **kwargs)
        if isinstance(original, dict):
            if not record.get("relation"):
                if "relation" in original and "head" in original:
                    record["relation"] = str(original.get("relation") or "")
                elif "subject_id" in original and "type" in original:
                    record["relation"] = str(original.get("type") or "")
                elif "type" in original and "name" in original:
                    record["relation"] = str(original.get("type") or "")
            if not record.get("tail"):
                if "head" in original and "tail" in original:
                    head = str(original.get("head") or "")
                    tail = str(original.get("tail") or "")
                    record["tail"] = f"{head} → {tail}" if head and tail else (tail or head)
                elif "name" in original:
                    record["tail"] = str(original.get("name") or "")
        for field in ("page_id", "block_ref", "line_id", "reading_order", "source_hash", "bbox", "quote"):
            if field in verified:
                record[field] = copy.deepcopy(verified[field])
        if reason == "llm_rejected_rule_item":
            record["rejected_item"] = copy.deepcopy(original)
        unresolved.append(record)
    rejection_proof = {}
    for key, mapping, items, rejected in (("rule_entity_reviews", emap, original_entities, rejected_e), ("rule_relation_reviews", rmap, original_triples, rejected_r)):
        for row in data[key]:
            idx, verdict = mapping[row["rule_id"]], row["verdict"]
            item = items[idx]
            if key == "rule_relation_reviews" and verdict == "keep":
                explicit_keep.add(idx)
            if verdict in {"reject", "uncertain"}:
                precise = []
                for attr in ("evidence", "subject_evidence", "relation_evidence", "condition_evidence"):
                    for ev in getattr(item, attr, []) or []:
                        if isinstance(ev, dict) and type(ev.get("start")) is int and type(ev.get("end")) is int:
                            precise.append(ev)
                locs = []
                for ev in row["evidence"]:
                    try:
                        loc = locate([ev])[0]
                    except (ValueError, TypeError, KeyError):
                        continue
                    if loc["block_ref"] not in _refs(item):
                        continue
                    if precise and not any(loc["block_ref"] == span.get("block_ref") and
                                           loc["start"] < span["end"] and span["start"] < loc["end"]
                                           for span in precise):
                        continue
                    locs.append(loc)
                if verdict == "uncertain":
                    drop = key == "rule_relation_reviews" and drop_uncertain_relations
                    if drop:
                        rejected.add(idx)
                    audit("llm_uncertain_rule_item", item, rule_id=row["rule_id"], detail=row["reason"],
                          evidence=locs, retained=not drop)
                    continue
                if not row["reason"].strip() or not locs:
                    stats["invalid_rejections"] += 1
                    continue
                rejected.add(idx)
                if key == "rule_entity_reviews":
                    rejection_proof[idx] = (row["rule_id"], row["reason"], locs)
                audit("llm_rejected_rule_item", item, rule_id=row["rule_id"], detail=row["reason"], evidence=locs)
    # A dependent edge is removed only when its entry identity and endpoint occurrence agree.
    for ei in rejected_e:
        ent = original_entities[ei]
        for ri, triple in enumerate(original_triples):
            if ri in rejected_r or ri in explicit_keep or ent.page_id != triple.page_id or ent.name not in (triple.head, triple.tail):
                continue
            same_entry = bool(ent.entry_id and triple.entry_id and ent.entry_id == triple.entry_id)
            same_occurrence = bool(_refs(ent) & _refs(triple))
            if triple.entry_id and triple.entry_id != ent.entry_id:
                continue
            # Equal names and a common entry can still denote distinct occurrences.
            endpoint = triple.subject_evidence if ent.name == triple.head else triple.relation_evidence
            if ent.evidence and endpoint:
                left = [ev for ev in ent.evidence if isinstance(ev, dict) and
                        type(ev.get("start")) is int and type(ev.get("end")) is int]
                right = [ev for ev in endpoint if isinstance(ev, dict) and
                         type(ev.get("start")) is int and type(ev.get("end")) is int]
                if left and right and not any(a.get("block_ref") == b.get("block_ref") and
                                               a["start"] < b["end"] and b["start"] < a["end"]
                                               for a in left for b in right):
                    continue
            # Legacy carry edges can lack entry IDs and refer only to a later block.
            # Associate them only with the nearest preceding matching entity anchor.
            if not (same_entry or same_occurrence) and not ent.entry_id and not triple.entry_id and triple.subject_rule == "carry":
                relation_positions = [offsets[r] for r in _refs(triple) if r in offsets]
                relation_pos = min(relation_positions) if relation_positions else None
                anchors = [(min(offsets[r] for r in _refs(e) if r in offsets), i)
                           for i, e in enumerate(original_entities)
                           if e.page_id == triple.page_id and e.name == ent.name and
                           any(r in offsets for r in _refs(e))]
                preceding = [(p, i) for p, i in anchors if relation_pos is not None and p <= relation_pos]
                same_occurrence = bool(preceding and max(preceding)[1] == ei and
                                       sum(p == max(preceding)[0] for p, _ in preceding) == 1)
            if not (same_entry or same_occurrence):
                continue
            rejected_r.add(ri)
            rule_id, detail, proof = rejection_proof[ei]
            audit("llm_rejected_rule_item", triple, rule_id=rule_id, detail=detail,
                  evidence=copy.deepcopy(proof), dependent_entity=ei)
    stats["entities_rejected"], stats["relations_rejected"] = len(rejected_e), len(rejected_r)
    entities = [e for i, e in enumerate(entities) if i not in rejected_e]
    triples = [t for i, t in enumerate(triples) if i not in rejected_r]

    # Use actual raw name spans, never normalized text as a quotation.
    anchors = {}
    anchor_options = {}
    for ident, idx in emap.items():
        if idx in rejected_e:
            continue
        e = original_entities[idx]
        options = []
        for ev in e.evidence or []:
            try:
                for loc in locate([{k: ev[k] for k in ("block_ref", "quote", "start") if k in ev}]):
                    for raw in (e.value, e.name):
                        if not raw or normalize_text(raw) != normalize_text(e.name):
                            continue
                        for raw_slice, s_off, _ in find_normalized_spans(loc["quote"], raw):
                            options.append((raw_slice, loc["block_ref"], loc["start"] + s_off))
            except (ValueError, KeyError, TypeError):
                pass
        if not options and e.evidence:
            # A rule entity can span adjacent columns. Its explicit evidence must
            # never fall through to an arbitrary same-name hit in either block.
            try:
                proof = [{k: ev[k] for k in ("block_ref", "quote", "start") if k in ev}
                         for ev in e.evidence]
                located_name_spans(e.name, locate(proof))
                anchors[ident] = dict(id=ident, name=e.name, type=e.type, evidence=proof)
            except (ValueError, KeyError, TypeError):
                pass
            continue
        if not options:
            for ref in sorted(_refs(e)):
                b = by_ref.get(ref)
                if b:
                    for raw in (e.value, e.name):
                        if not raw or normalize_text(raw) != normalize_text(e.name):
                            continue
                        for raw_slice, s_off, _ in find_normalized_spans(b.text, raw):
                            options.append((raw_slice, ref, s_off))
        options = sorted(set(options), key=lambda x: (offsets.get(x[1], 0) + x[2], x[1], x[2], x[0]))
        if options:
            anchor_options[ident] = options
            name, ref, start = options[0]
            anchors[ident] = {"id": ident, "name": name, "type": e.type, "evidence": [{"block_ref": ref, "quote": name, "start": start}]}
    candidates = {x["id"]: copy.deepcopy(x) for x in data["missing_entities"]}
    candidates.update(anchors)
    used, accepted_ids = set(), set()
    accepted_entities, accepted_triples = [], []
    def occurrence_spans(item):
        spans = []
        for ev in getattr(item, "evidence", []) or []:
            try:
                loc = locate([{k: ev[k] for k in ("block_ref", "quote", "start") if k in ev}])[0]
                spans.append((loc["block_ref"], loc["start"], loc["end"]))
            except (ValueError, KeyError, TypeError):
                continue
        return spans
    rejected_occurrences = [(original_entities[i], _refs(original_entities[i]), occurrence_spans(original_entities[i])) for i in sorted(rejected_e)]
    def proposal_audit(item, reason, kind):
        stats["rejected_additions"] += 1
        proof = []
        for field in ("evidence", "relation_evidence", "subject_evidence"):
            for ev in item.get(field, []) if isinstance(item, dict) else []:
                try:
                    proof.extend(locate([ev]))
                except (ValueError, TypeError, KeyError):
                    continue
        extra = {}
        if kind == "relation" and isinstance(item, dict):
            s_cand = candidates.get(item.get("subject_id"))
            o_cand = candidates.get(item.get("object_id"))
            if s_cand or o_cand:
                s_name = s_cand["name"] if s_cand else str(item.get("subject_id") or "")
                o_name = o_cand["name"] if o_cand else str(item.get("object_id") or "")
                extra["tail"] = f"{s_name} → {o_name}"
        audit(reason, item, evidence=proof, proposal_kind=kind,
              item_id=item.get("id", "") if isinstance(item, dict) else "", **extra)
    def blocked_rejected(item):
        refs = {e.get("block_ref") for e in item.get("evidence", []) if isinstance(e, dict)}
        try:
            locs = locate(item.get("evidence"))
        except (ValueError, TypeError):
            locs = []
        for e, er, spans in rejected_occurrences:
            if normalize_text(item.get("name", "")) != normalize_text(e.name) or item.get("type") != e.type or not refs & er:
                continue
            if not spans or not locs or any(loc["block_ref"] == ref and loc["start"] < end and start < loc["end"] for loc in locs for ref, start, end in spans):
                return True
        return False
    blocked_ids = set()
    for ident, item in list(candidates.items()):
        if ident in anchors:
            continue
        if blocked_rejected(item):
            blocked_ids.add(ident)

    def validate_one(ents, rels, unres=()):
        try:
            return validate_candidates(blocks, targets, {"output": {"entities": ents, "relations": rels, "unresolved": list(unres)}},
                                       is_demo=is_demo, _scopes=scopes, reject_pronoun_anchors=True)
        except Exception:
            from extract.llm_validate import ValidationResult
            return ValidationResult("failure", error="validation_gate_failed")
    def entry_at(point):
        return next(((p, name) for p, name in reversed(titles) if p <= point), None)
    def pick_anchor_candidate(ident, rel_locs):
        cand = candidates[ident]
        opts = anchor_options.get(ident)
        if not opts or len(opts) <= 1:
            return cand
        for raw_slice, ref, start in opts:
            end = start + len(raw_slice)
            if any(ref == b["block_ref"] and start < b["end"] and b["start"] < end for b in rel_locs):
                return {"id": ident, "name": raw_slice, "type": cand["type"],
                        "evidence": [{"block_ref": ref, "quote": raw_slice, "start": start}]}
        return cand
    for rel in data["missing_relations"]:
        ids = [rel[k] for k in ("subject_id", "object_id", "entry_anchor_id")]
        used.update(i for i in ids if i in candidates and i not in anchors)
        try:
            if any(i not in candidates or i in blocked_ids for i in ids):
                raise ValueError("unknown_endpoint_or_anchor")
            sid, oid, aid = ids
            subloc, relloc = locate(rel["subject_evidence"]), locate(rel["relation_evidence"])
            rel_candidates = {i: pick_anchor_candidate(i, subloc if i == sid else relloc)
                              for i in dict.fromkeys(ids)}
            spans = {i: located_name_spans(c["name"], locate(c["evidence"])) for i, c in rel_candidates.items()}
            for ident, proof, reason in ((sid, subloc, "subject_not_in_evidence"),
                                         (oid, relloc, "relation_object_evidence_mismatch")):
                for ref, start, end in spans[ident]:
                    if not any(loc["block_ref"] == ref and loc["start"] <= start and end <= loc["end"]
                               for loc in proof):
                        raise ValueError(reason)
            # Compare actual occurrences, not the start of a possibly broad quotation.
            # Even unclassified page prefixes cannot attach to a later formula.
            anchor_start = min(offsets[ref] + a for ref, a, _ in spans[aid])
            anchor_end = max(offsets[ref] + z for ref, _, z in spans[aid])
            scope = entry_at(anchor_start)
            formula_ingredient = rel["type"] in {"组成", "剂量"} and rel_candidates[aid]["type"] == "方剂"
            for ident in (sid, oid):
                if ident == aid:
                    continue
                for ref, a, z in spans[ident]:
                    point = offsets[ref] + a
                    if formula_ingredient and point < anchor_end:
                        raise ValueError("relation_entry_scope_mismatch")
                    if any(entry_at(p) not in (None, scope) for p in (point, offsets[ref] + z - 1)):
                        raise ValueError("relation_entry_scope_mismatch")
            result = validate_one(list(rel_candidates.values()), [rel])
            if result.status == "failure":
                return fallback("validation_gate_failed")
            if not result.triples:
                raise ValueError(result.unresolved[0]["reason"] if result.unresolved else "relation_rejected")
            entry = original_entities[emap[ids[2]]].entry_id if ids[2] in anchors else ""
            old_entry = result.triples[0].entry_id
            if entry:
                for item in result.entities + result.triples:
                    if item.entry_id == old_entry:
                        item.entry_id = entry
            if any(old.page_id == result.triples[0].page_id and old.head == result.triples[0].head
                   and old.relation == result.triples[0].relation and old.tail == result.triples[0].tail
                   and old.qualifier == result.triples[0].qualifier
                   and ((old.entry_id and old.entry_id == result.triples[0].entry_id)
                        or bool(_refs(old) & _refs(result.triples[0]))) for old in (original_triples[i] for i in rejected_r)):
                raise ValueError("rejected_rule_occurrence")
            accepted_triples.extend(result.triples)
            accepted_ids.update(ids)
            accepted_entities.extend(e for e in result.entities if not any(normalize_text(rel_candidates[i]["name"]) == e.name and rel_candidates[i]["type"] == e.type for i in ids if i in anchors))
        except (ValueError, TypeError, KeyError) as exc:
            proposal_audit(rel, str(exc), "relation")
    for ident, item in ((i, x) for i, x in candidates.items() if i not in anchors):
        if ident in accepted_ids:
            continue
        if ident in blocked_ids:
            proposal_audit(item, "rejected_rule_occurrence", "entity")
            continue
        result = validate_one([item], [])
        if result.status == "failure":
            return fallback("validation_gate_failed")
        if not result.entities:
            proposal_audit(item, result.unresolved[0]["reason"] if result.unresolved else "outside_target", "entity")
        elif ident in used:
            # Verified text does not establish ownership. Keep an auditable,
            # separately addressable candidate and never publish an orphan edge.
            e = result.entities[0]
            stats["rejected_additions"] += 1
            audit("候选实体原文已定位，归属待核", item, proposal_kind="entity", item_id=ident,
                  evidence=e.evidence, detail="关联关系未通过校验，保留原文位置供复核")
            unresolved[-1]["candidate_anchor"]["review"]["verified_entity"] = {
                "name": e.name, "type": e.type, "value": e.value, "evidence": e.evidence}
        else:
            accepted_entities.extend(result.entities)
    if data["unresolved"]:
        needed_ids = []
        for u_item in data["unresolved"]:
            for cid in (u_item.get("candidate_subject_ids") or []):
                if cid in candidates and cid not in needed_ids:
                    needed_ids.append(cid)
        result = validate_one([candidates[cid] for cid in needed_ids], [], data["unresolved"])
        if result.status == "failure":
            return fallback("validation_gate_failed")
        u_len = len(data["unresolved"])
        unresolved.extend(result.unresolved[-u_len:] if len(result.unresolved) >= u_len else result.unresolved)

    def entity_key(e):
        return (e.page_id, e.entry_id, e.name, e.type, e.block_ref, e.quote)
    for e in sorted(accepted_entities, key=entity_key):
        if any(x.page_id == e.page_id and x.name == e.name and x.type == e.type and ((x.entry_id and x.entry_id == e.entry_id) or (not x.entry_id and _refs(x) & _refs(e))) for x in entities):
            continue
        e.extractor = "llm_review"
        entities.append(e)
        stats["entities_added"] += 1
    def triple_key(t):
        return (t.page_id, t.entry_id, t.head, t.relation, t.tail, t.qualifier)

    def same_ingredient(left, right):
        # 复核证据可能是更长的引文，只允许同一处原药名重叠。
        if not left.ingredient_position() or not right.ingredient_position():
            return True
        field = 'relation_evidence' if left.relation == '组成' else 'subject_evidence'
        return any(a.get("block_ref") == b.get("block_ref") and a["start"] < b["end"] and b["start"] < a["end"]
                   for a in getattr(left, field) for b in getattr(right, field))

    for t in sorted(accepted_triples, key=lambda t: (triple_key(t), _json(asdict(t)))):
        match = next((x for x in triples if (x.page_id, x.head, x.relation, x.tail, x.qualifier) ==
                      (t.page_id, t.head, t.relation, t.tail, t.qualifier)
                      and same_ingredient(x, t)
                      and ((x.entry_id and x.entry_id == t.entry_id) or
                           (not x.entry_id and bool(_refs(x) & _refs(t))))), None)
        if match:
            if match.ingredient_position():
                # 已有精确证据。再次拼接同一位置的长引文会破坏表格定位。
                continue
            for attr in ("subject_evidence", "relation_evidence", "condition_evidence", "evidence_refs"):
                existing = getattr(match, attr)
                for value in getattr(t, attr):
                    if value not in existing:
                        existing.append(copy.deepcopy(value))
            continue
        t.subject_rule = "llm_review"
        triples.append(t)
        stats["relations_added"] += 1
    if any(x.validate() for x in entities + triples):
        return fallback("invalid_merged_results")
    entities.sort(key=lambda x: (entity_key(x), _json(asdict(x))))
    triples.sort(key=lambda x: (triple_key(x), _json(asdict(x))))
    unresolved.sort(key=_json)
    stats["unresolved_count"] = len(unresolved)
    return MergeResult(entities, triples, unresolved, "success_with_results" if entities or triples else "success_empty", "", stats, ocr_suspects=ocr_suspects)
