"""Read-only formula cards over the sealed, instance-based workbench projection.

Only the review replay supplies human decisions. The candidate graph uses these
same rows. Publication and approved QA have their own stricter projection.
"""
from __future__ import annotations

from collections import Counter
import re

from extract.semantic_card.fields import ABSENT

# A6 retains image checks on all H1 candidates. They can still be offered for
# comparison with a scan. Structural/ownership conflicts stay in review.
_IMAGE_ONLY = {"source_review", "title_source_review", "condition_scope_requires_review",
               "operation_scope_requires_review", "composition_unresolved"}
_SHOWN = {"located", "verified", "published"}
_ILLEGIBLE = re.compile(r"[#＃□■�?？]|缺字|闕文|残损|殘缺|〔缺〕|^待核$")


def _located(fact):
    return (fact and fact["value"].strip() and fact["evidence"] and not fact["blocked"]
            and fact["decision"] == "pending")


def _status(fact, facts):
    if not _located(fact):
        return "pending"
    deps = [facts[k] for k in fact["dependencies"]]
    if all(_located(d) and d["text_verified"] and d["semantic_verified"] for d in [fact, *deps]):
        if all(d["publish_approved"] for d in [fact, *deps]):
            return "published"
        return "verified"
    return "located"


def _cell(name, key, raw, facts, members, duplicated):
    fact = facts.get(key)
    state = _status(fact, facts)
    if fact and fact["decision"] != "pending":
        return "pending"
    if name == "dose" and fact and fact.get("unresolved") and not fact["manual"]:
        return "unresolved"
    if name == "dose" and fact and fact.get("adjacent") and _located(fact):
        return state
    if fact and fact["kind"] == "shared":
        if fact.get("image_review") and fact["members"] == members[key]:
            return "image_checked"
        if (fact["blocked"] or fact["members"] != members[key] or len(members[key]) < 2
                or raw["occurrence_id"] not in fact["members"]):
            return "conflict"
        # Even a located, syntactically valid group is not a per-herb dose
        # until both the scope and every member's attribution are verified.
        return state if state in ("verified", "published") else "scope"

    if state in ("verified", "published") or (fact and fact["manual"] and _located(fact)):
        return state

    reasons = set(raw["field_reasons"].get(name, ())) - _IMAGE_ONLY
    if name == "processing" and fact and (key in duplicated or fact["value"].startswith(("并","並","俱","均","各"))):
        return "conflict"  # No auditable shared-processing scope in this protocol.
    if name == "dose" and "possible_unlisted_scope" in raw["warnings"]:
        return "pending"
    if reasons:
        if any(word in reason for reason in reasons for word in (
            "conflict", "overlap", "crosses", "outside", "another_mention", "different_relations",
        )):
            return "conflict"
        return "pending"
    # Only closed negative evidence from A6 qualifies. An absent key, a model
    # placeholder or an unlocated quote is insufficient.
    if (name in {"dose", "processing"} and raw["field_states"].get(name) == ABSENT
            and (not fact or not (fact["value"] or fact["hint"] or fact["manual"]))
            and (name != "dose" or raw["dose_status"] == "原文未载")):
        return "absent"
    return state


def _processing_duplicates(facts):
    seen, conflicts = {}, set()
    for key, field in facts.items():
        if field["kind"] != "processing" or field["decision"] == "reject":
            continue
        for ev in field["evidence"]:
            loc = (ev["page_id"], ev["block_ref"], ev["start"], ev["end"])
            if loc in seen:
                conflicts.update([seen[loc], key])
            seen[loc] = key
    return conflicts


def _review_gaps(current, duplicates):
    """Keep display-only safety holds reachable even on otherwise clean OCR.

    Do not duplicate any subject already reachable in an A6 ticket. IDs and
    decisions refer to the same versioned facts; this adds no new review power.
    """
    covered = {k for t in current["tickets"] for k in t["keys"]}
    for key, f in current["facts"].items():
        if key in covered:
            continue
        kind = f["kind"]
        if kind in {"title","owner"} and _ILLEGIBLE.search(f["original"]):
            reason = "原文字形不完整，建议对照原图。"
        elif kind == "processing" and (key in duplicates or f["original"].startswith(("并","並","俱","均","各"))):
            reason = "炮制范围可能涉及多味，请逐味核对归属。"
        else:
            continue
        current["tickets"].append(dict(
            id="display-" + key, kind="title_boundary" if kind == "title" else "ingredient",
            formula_id=f["formula_id"], label=f["label"], keys=[key], reasons=[reason],
            high=True, count=1, evidence=f["evidence"], deferred=f["decision"] == "defer",
            resolved=f["semantic_verified"] or f["decision"] == "reject"))


def build_tables(current, view):
    """Bind display rows to A6 by entry and mention identity, preserving order."""
    facts = current["facts"]
    forms = {f["entry_id"]: f for f in view["formulas"]}
    duplicated = _processing_duplicates(facts)
    _review_gaps(current, duplicated)
    pending = Counter(t["formula_id"] for t in current["tickets"] if not t["resolved"])
    tables = []
    for form in current["formulas"]:
        fid = form["id"]
        source = forms[fid]
        title = facts[form["title"]]
        state = _status(title, facts)
        if state not in _SHOWN or (state == "located" and (
                (source.get("title_risk") or {}).get("high") or _ILLEGIBLE.search(title["value"]))):
            continue
        rows, mentions = [], []
        attributes = [k for k in form["attributes"] if _located(facts[k])]
        columns = {r["occurrence_id"]: r for r in source["rows"]}
        members = {}
        for row in form["rows"]:
            fields = row["fields"]
            owner = facts[fields["owner"]]
            raw = columns.get(row["id"], {"field_reasons":{}, "warnings":[], "field_states":{}, "dose_status":""})
            columns[row["id"]] = raw
            owner_state = _status(owner, facts)
            if owner_state not in _SHOWN:
                continue
            if owner_state == "located":
                problems = {reason for field in ("herb","owner","role","composition")
                            for reason in raw["field_reasons"].get(field, ())}
                if problems - _IMAGE_ONLY or _ILLEGIBLE.search(owner["value"]):
                    # Keep identified mentions visible without asserting that
                    # everything in a preparation paragraph belongs in the base.
                    zone = next((s.removeprefix('model_zone_') for s in sorted(problems) if s in ("model_zone_制法","model_zone_服法")), None)
                    if zone and not _ILLEGIBLE.search(owner["value"]):
                        mentions.append(dict(id=row["id"], owner=fields["owner"], zone=zone))
                    continue
            members.setdefault(fields["dose"], []).append(row["id"])
            rows.append(dict(id=row["id"], fields=fields, variant=owner["variant"],
                             states={"owner": owner_state}))

        pages = {e["page_no"] for k in [form["title"], *attributes, *(m["owner"] for m in mentions)]
                 for e in facts[k]["evidence"]}
        for row in rows:
            fields = row["fields"]
            for name in ("dose", "processing", "condition", "operation"):
                if name in fields or name == "processing":
                    row["states"][name] = _cell(name, fields.get(name), columns[row["id"]],
                                                facts, members, duplicated)
            pages.update(e["page_no"] for name, k in fields.items()
                         if row["states"][name] in _SHOWN or row["states"][name] == "scope"
                         for e in facts[k]["evidence"])
        tables.append(dict(id=fid, title=form["title"], state=state, rows=rows, pages=sorted(pages),
                           attributes=attributes, mentions=mentions, pending=pending[fid]))
    return dict(formulas=tables, count=len(tables), herbs=sum(len(t["rows"]) for t in tables),
                mentions=sum(len(t["mentions"]) for t in tables))
