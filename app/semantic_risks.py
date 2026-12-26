"""Risk triage for the workbench. No classification confers approval."""
from __future__ import annotations

from collections import Counter, defaultdict

from app.semantic_dose_scope import MARKER_RISK
from app.semantic_source import source_flags
from extract.deepseek_primary.assist import administration_quantity
from extract.semantic_card.protocol import fingerprint

_FLAG_LABELS = {
    "low_confidence": "OCR 置信度不足",
    "edited": "正文校勘后需核对字形",
    "missing_image": "原图或定位缺失",
    "evidence_review": "原文证据待核对",
    "alignment_review": "列对齐存疑，请按半叶核对",
    "damaged": "原文有缺损标记，请对照原图",
}
_ONLY_SOURCE = {"source_review", "title_source_review"}
_GROUP_SOURCE = _ONLY_SOURCE | {"group_source_review", "group_scope_not_proven",
                                 "group_scope_requires_review"}
_STRUCTURAL = {"quantity_crosses_member", "same_amount_different_relations", "herb_ungrounded",
               "title_attribute_overlap", "model_zone_制法", "model_zone_服法",
               "scope_order_conflict", "group_unplaced_member", "outside_scope"}
_OPTION = "H1 未提供逐字置信度，可按需核图。"


def _origins(item):
    """Older receipts used the same 'review' bit for low and absent scores."""
    result = {}
    for b in item["blocks"]:
        ref = b["block_ref"]
        origin = item["origins"][ref]
        ocr = b.get("ocr", {})
        flags = ocr.get("flags")
        if flags is None:
            flags = source_flags(ocr.get("engine"), b.get("conf"), b["text"],
                                 b.get("text_original", b["text"]) != b["text"],
                                 origin.get("image_version"), ocr.get("evidence_status", ""),
                                 origin["geometry"])
            if ocr.get("source_review") and ocr.get("engine") != "h1_v2" and not flags:
                flags.append("evidence_review")
        unscored = ocr.get("engine") == "h1_v2" and b.get("conf") is None and not flags
        result[ref] = (flags, unscored)
    return result


def _finalize(ticket, facts):
    subjects = [facts[k] for k in ticket["keys"]]
    # Removed rows must not leave a dangling pending check for a dose or
    # processing step. A multi-member scope still needs a new boundary.
    def disposition(field):
        parents = [field]
        if field.get("formula_id") and field["kind"]!="issue":
            parents.append(facts[field["formula_id"]+"/title"])
        if field["kind"] in ("dose","processing","condition","operation") and field.get("occurrence_id"):
            parents.append(facts[field["occurrence_id"]+"/owner"])
        if any(p["decision"]=="reject" for p in parents):
            return "resolved"
        if any(p["decision"]=="defer" for p in parents):
            return "deferred"
        return "resolved" if field["semantic_verified"] or field.get("image_review") else "pending"
    states = {disposition(field) for field in subjects}
    ticket["resolved"] = states == {"resolved"}
    ticket["deferred"] = "deferred" in states and "pending" not in states
    ticket["bucket"] = ("resolved" if ticket["resolved"] else "deferred" if ticket["deferred"]
                        else ticket["level"])
    ticket["high"] = ticket["level"] == "high"


def _supplements(model, covered):
    """Keep optional image checks and blocked shared scopes reachable without fan-out."""
    facts = model["facts"]

    def candidate(kind, label, fid, keys):
        keys = [k for k in keys if k not in covered and (facts[k]["unscored_ocr"] or
                facts[k]["source_flags"] or facts[k]["kind"] == "shared") and
                (facts[k]["evidence"] or facts[k]["kind"] == "shared")]
        if not keys:
            return
        covered.update(keys)
        yield dict(id="check-"+fingerprint([fid, keys])[:20], kind=kind, label=label, formula_id=fid,
                   codes=["source_review"], reasons=[], keys=keys, high=False, count=1,
                   evidence=[e for k in keys for e in facts[k]["evidence"]])

    for form in model["formulas"]:
        fid = form["id"]
        yield from candidate("title_boundary", "方题", fid, [form["title"]])
        for row in form["rows"]:
            keys = list(row["fields"].values())
            yield from candidate("ingredient", "药味及字段", fid, [k for k in keys if facts[k]["kind"]!="shared"])
            for k in keys:
                if facts[k]["kind"] == "shared":
                    yield from candidate("shared_dose", "共享剂量", fid, [k])
        groups = defaultdict(list)
        for k in form["attributes"]:
            groups[facts[k]["label"]].append(k)
        for name, keys in groups.items():
            yield from candidate("attribute", name, fid, keys)


def receipt(ticket, facts):
    """The review concerns a concrete ticket, never an implicit release of all its fields."""
    keys = list(ticket["keys"])
    # Bind to the actual values and named members. Later manual corrections
    # must reopen a warning even when the ticket ID does not change.
    linked = dict.fromkeys(keys)
    for key in keys:
        linked.update(dict.fromkeys(facts[key]["dependencies"]))
    subjects = [dict(id=k, value=facts[k]["value"], members=facts[k]["members"],
                     evidence=facts[k]["evidence"], scope=facts[k].get("scope", []))
                for k in linked]
    return dict(id=ticket["id"], label=ticket["label"], kind=ticket["kind"],
                level=ticket["level"], keys=keys, links=list(linked), formula_id=ticket["formula_id"],
                signature=fingerprint([ticket["id"], subjects, ticket["evidence"]]))


def organize(model, item, confirmations=None):
    """Group only checks for the same defect. Keep independent issues and evidence."""
    facts = model["facts"]
    origins = _origins(item)
    offsets = {}
    raw = "".join(b["text"] for b in item["blocks"])
    cursor = 0
    for b in item["blocks"]:
        offsets[b["block_ref"]] = cursor
        cursor += len(b["text"])
    for f in facts.values():
        proof = f["evidence"] + f.get("scope", [])
        f["source_flags"] = sorted({flag for e in proof for flag in origins[e["leaf_ref"]][0]})
        f["unscored_ocr"] = any(origins[e["leaf_ref"]][1] for e in proof)
        f["risk_level"] = "normal"
    inputs, covered = [], set()
    for t in model["tickets"]:
        if t["kind"] == "ingredient":
            # The group already owns this decision, once for all its members.
            keys = [k for k in t["keys"] if facts[k]["kind"]!="shared"]
            if not keys:
                continue
            t["keys"] = keys
        if t["kind"] == "unassigned_amount" and t["evidence"]:
            a, z = t["evidence"][0], t["evidence"][-1]
            if administration_quantity(raw, offsets[a["leaf_ref"]]+a["leaf_start"],
                                       offsets[z["leaf_ref"]]+z["leaf_end"]):
                continue
        inputs.append(t)
        covered.update(t["keys"])
    inputs.extend(_supplements(model, covered))
    groupings, tickets = {}, []
    for t in inputs:
        keys = t["keys"]
        subject = facts[keys[0]]
        codes = set(t.get("codes", ()))
        kind = t["kind"]
        flags = {reason for k in keys for reason in facts[k]["source_flags"]}
        labels = [_FLAG_LABELS[s] for s in sorted(flags)]
        pure = bool(codes) and codes <= _ONLY_SOURCE
        merge = None
        level = "medium"
        if kind == "shared_dose" and subject.get("ocr_marker"):
            level = "high"
            t["count"] = len(subject["members"]) or 1
            t["label"] = "剂量字形 · 名 → 各"
            t["codes"] = list(dict.fromkeys([*t.get("codes",()), "ocr_dose_marker"]))
            t["reasons"] = (["已保留原字「名」，取消本处改正。"] if subject["decision"]=="reject"
                            else [MARKER_RISK] + ([subject["blocked"]] if subject["blocked"] else []))
        elif kind == "shared_dose" and subject["kind"] == "shared":
            t["count"] = len(subject["members"])
            conflict = subject.get("confirm_blocked") if not subject["semantic_verified"] else ""
            if subject.get("image_only"):
                t["reasons"] = ["共享引文未完整定位，仅可按原图核对。"]
            elif subject.get("scope_caution"):
                level = "high"
                t["reasons"] = [subject["scope_caution"]]
            elif subject["blocked"] or conflict:
                level = "high"
                t["reasons"] = [subject["blocked"] or conflict]
            elif flags or (codes - _GROUP_SOURCE) or (subject.get("trace") or {}).get("inferred"):
                t["reasons"] = labels + ["请核对共享范围词和全部成员。"]
            else:
                level = "optional"
                t["reasons"] = ["共同引文及成员已定位，仍为共享范围候选。"]
        elif pure:
            if flags:
                level = "high" if flags & {"missing_image", "damaged"} else "medium"
                # Pin the group to the affected page/half, not the entire book.
                affected = [k for k in keys if facts[k]["source_flags"]]
                t["keys"] = affected
                t["evidence"] = [e for k in affected for e in facts[k]["evidence"]
                                 if origins[e["leaf_ref"]][0]]
                leaves = tuple(sorted({e["leaf_id"] for e in t["evidence"]}))
                if leaves:
                    merge = (t["formula_id"], leaves, tuple(sorted(flags)))
                    t.update(kind="source_check", label="原图与列定位", count=len(affected))
                t["reasons"] = labels
            elif all(facts[k]["unscored_ocr"] for k in keys if facts[k]["evidence"]) and any(
                    facts[k]["unscored_ocr"] for k in keys):
                level = "optional"
                t["reasons"] = [_OPTION]
            elif not t["reasons"]:
                t["reasons"] = ["请核对原文引文。"]
        else:
            if (t["high"] or kind in ("unplaced","unlocated_title","owner_candidate")
                    or codes & _STRUCTURAL or "missing_image" in flags or "damaged" in flags):
                level = "high"
            t["reasons"] = [s for s in t["reasons"] if s!="OCR 字形需核图"] + labels
        t["level"] = level
        if merge and merge in groupings:
            parent = groupings[merge]
            parent["keys"] = list(dict.fromkeys(parent["keys"] + t["keys"]))
            parent["evidence"].extend(e for e in t["evidence"] if e not in parent["evidence"])
            parent["count"] = len(parent["keys"])
            continue
        if merge:
            groupings[merge] = t
        tickets.append(t)
    counts = Counter()
    by_formula = Counter()
    for t in tickets:
        _finalize(t, facts)
        record = (confirmations or {}).get(t["id"])
        if record and record["ticket"] == receipt(t, facts):
            t.update(resolved=True, deferred=False, bucket="resolved", confirmed_review=record["id"])
            for key in t["keys"]:
                facts[key].setdefault("confirmed_reviews", {})[t["id"]] = record["id"]
        counts[t["bucket"]] += 1
        if t["bucket"] in ("high","medium"):
            by_formula[t["formula_id"]] += 1
        # Completing a check must never make an unsupported field eligible
        # for bulk approval or silently change its graph status.
        if t["bucket"] in ("high","medium") or t.get("confirmed_review") and t["level"]!="optional":
            for k in t["keys"]:
                if not facts[k]["semantic_verified"] and facts[k]["risk_level"] != "high":
                    facts[k]["risk_level"] = t["level"]
    for form in model["tables"]["formulas"]:
        form["pending"] = by_formula[form["id"]]
    model["tickets"] = tickets
    model["review_counts"] = dict(pending=counts["high"]+counts["medium"], total=len(tickets),
        **{k:counts[k] for k in ("high","medium","optional","resolved","deferred")})


def confirmation_keys(form, facts):
    """Only visible, non-conflicting fields. Parent and full group coverage come first."""
    order = {}
    def include(key):
        f = facts[key]
        if (f["decision"] != "pending" or f["blocked"] or f.get("graph_hold") or f.get("image_only")
                or not f["evidence"] or not f["value"].strip()
                or f["risk_level"] != "normal" and not f["semantic_verified"]
                or any(k not in order for k in f["dependencies"])):
            return
        order[key] = None
    include(form["title"])
    for row in form["rows"]:
        include(row["fields"]["owner"])
    for row in form["rows"]:
        for name, key in row["fields"].items():
            if name != "owner" and row["states"].get(name) in {"located","verified","published","scope"}:
                include(key)
    for key in form["attributes"]:
        include(key)
    return list(order)
