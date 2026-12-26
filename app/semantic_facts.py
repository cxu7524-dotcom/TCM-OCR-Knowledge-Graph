"""Build addressable review subjects from the sealed 5.5 display contract.

One shared subject owns the full scope. Its members do not also have separate
publishable scalar doses. Machine field_states never become operator decisions.
"""
from __future__ import annotations

from collections import defaultdict
import re

from app.semantic_dose_scope import attach_scopes, restore_declarations, hold_uncertain_scopes, _safe
from extract.semantic_card.layout import compact_literal
from app.semantic_source import Locations, SourceError
from extract.semantic_card.protocol import fingerprint

LABELS = {"title":"方题", "owner":"药味归属", "dose":"剂量", "processing":"炮制", "shared":"共享剂量",
          "operation":"加减", "condition":"条件", "issue":"待核线索"}
ATTRIBUTES = {"主治","功效","别名","方歌","评注","引用","制法","服法","禁忌","其他"}
_LEGACY_UNITS = ("毫升","千克","毫克","兩","两","錢","钱","分","厘","斤","銖","铢","升","合","枚","片",
         "箇","个","丸","粒","盞","盏","斗","升","撮","束","條","条","根","握","寸","克","字","盎","滴","斛","具")
UNITS = _LEGACY_UNITS + ("銭",)
_RISK = {
    "uncovered_target":"目标窗缺少该方药味。仅提示相邻窗口的药名和候选归属，未纳入基本组成或共享剂量。",
    "source_review":"OCR 字形需核图", "title_source_review":"方题字形与边界待核",
    "group_source_review":"共享引文需核图", "group_scope_not_proven":"核对范围词及全部成员",
    "model_undecided":"模型未确定剂量", "discontinuous_or_reversed":"引文不连续或顺序异常",
    "model_uncertain":"候选不确定", "quote_absent":"引文未能原样匹配",
    "group_unplaced_member":"有成员未可靠定位", "herb_ungrounded":"药名无法唯一定位",
    "scope_order_conflict":"共享成员顺序有冲突", "invalid_group_schema":"共享组格式不完整",
    "scope_word_not_in_quote":"范围词缺失", "group_quote_absent":"共享引文缺失",
    "passage_cue":"可能把叙述误作方题", "unassigned_amount":"尚未归属的剂量",
    "repeated_isolated_prefix_conflict":"方题有重复前缀冲突", "composition_unresolved":"组成尚待确认",
    "outside_scope":"超出本方范围", "context_only":"只返回了上下文，目标范围需补查",
    "title_attribute_overlap":"方题和属性重叠", "ambiguous":"同文多处，需选择位置",
    "mixed_unlocated":"此段只定位到相邻内容，目标正文可能整段漏抽。请核对原文。",
    "unresolved_only":"该段只有未解决线索，未定位到方剂，请核对是否有遗漏。",
    "quantity_crosses_member":"剂量跨过其他药名，请核对实际归属。",
    "same_amount_different_relations":"同一处剂量存在不同归属。",
    "model_zone_制法":"药名出现在制法段，请核对是否属于基本组成。",
    "model_zone_服法":"药名出现在服法段，请核对是否属于基本组成。",
    "model_processing_uncertain":"炮制文字或归属不确定。",
    "wrong_location":"引文与所指位置不符。",
}
_TYPES = {"owner_candidate":"跨窗归属待核","title_boundary":"方题边界","ingredient":"药味及字段","shared_dose":"共享剂量",
          "attribute":"主治与功效等属性","coverage":"窗口异常或遗漏","unplaced":"药味未定位",
          "unlocated_title":"方题未定位","unassigned_amount":"未分配剂量"}


def dose_parts(value, *, compiler_version="2.0"):
    units = UNITS if compiler_version == "2.0" else _LEGACY_UNITS
    literal = compact_literal(value) if compiler_version == "2.0" else value
    base = literal.removesuffix("半") if len(literal) > 2 else literal
    unit = next((u for u in units if base.endswith(u) and len(base) > len(u)), "")
    return dict(dose=value, amount=base[:-len(unit)] if unit else "", unit=unit,
                fraction=literal[len(base):] if unit else "")


def _candidate(raw):
    if not isinstance(raw, str) or raw in {"-", "~", "!", "?"} or raw.startswith("@"):
        return ""
    return "".join(re.sub(r"^B\d+(?:\.S\d+)?(?:#\d+)?[：:]", "", s) for s in raw.split("|"))


def _reason(reason):
    return _RISK.get(reason, "需对照原图确认上下文及归属")


def _value(evs):
    return "".join(e["quote"] for e in evs)


def _fresh():
    return dict(text_verified=False, semantic_verified=False, publish_approved=False,
                text_review=None, relation_review=None, approval=None, decision="pending")


def _subject(key, kind, fid, evidence, *, deps=(), oid=None, value=None, label=None,
             hint="", blocked="", members=(), risks=(), variant=False):
    literal = _value(evidence)
    return dict(id=key, kind=kind, label=label or LABELS[kind], formula_id=fid, occurrence_id=oid,
                value=literal if value is None else value, original=literal or hint, hint=hint,
                evidence=evidence, dependencies=list(deps), members=list(members), variant=variant,
                risks=list(dict.fromkeys(_reason(r) for r in risks)), blocked=blocked,
                manual=False, **_fresh())


def shared_literal(proof, marker, dose, *, modern, building=False):
    """Use one value check for creation, confirmation and publication. Never rewrite proof."""
    if not all(isinstance(x, str) and x for x in (proof, marker, dose)):
        return False
    if modern:
        proof, marker, dose = map(compact_literal, (proof, marker, dose))
        if marker not in {"各", "俱", "均"} or not dose:
            return False
    if not building and not modern:
        return marker in proof and dose in proof
    return (proof.count(marker) == 1 and proof.count(dose) == 1
            and (not building or proof.index(marker) < proof.index(dose)))


def _shared(fid, gid, rows, loc, *, modern=False):
    members = [r["occurrence_id"] for r in rows]
    group = rows[0].get("group") or {}
    common = [loc.locate(r["located_fields"].get("shared", {}).get("evidence", [])) for r in rows]
    herbs = [loc.locate(r["located_fields"]["herb"]["evidence"]) for r in rows]
    dose = group.get("v", "")
    marker = group.get("m", "")
    ids = [r["candidate"].get("i") for r in rows]
    proof = _value(common[0])
    holds = {r for x in rows for r in x["field_reasons"].get("members", [])}
    structural = holds.intersection({"scope_order_conflict","invalid_group_schema","group_unplaced_member",
                                     "scope_word_not_in_quote","group_quote_absent"})
    def same_dose(row):
        value = (row["located_fields"].get("dose") or {}).get("value")
        return (isinstance(value,str) and compact_literal(value) == compact_literal(dose)
                if modern else value == dose)

    if modern:
        structural = holds - {"group_source_review","group_scope_requires_review","group_scope_not_proven"}
    valid = (len(ids) >= 2 and all(isinstance(i, str) and i for i in ids)
             and len(set(ids)) == len(ids) and ids == group.get("ids") and not structural
             and isinstance(marker,str) and isinstance(dose,str) and marker and dose
             and shared_literal(proof, marker, dose, modern=modern, building=True)
             and (not modern or all(map(_safe, rows)))
             and all(r.get("group") == group for r in rows)
             and all(same_dose(r) for r in rows)
             and all(c == common[0] for c in common) and all(herbs))
    deps = [fid+"/title"] + [o+"/owner" for o in members]
    fact = _subject(gid, "shared", fid, common[0], value=dose, deps=deps, members=members,
                    hint=proof or _candidate(group.get("q")),
                    risks=sorted(holds), blocked="" if valid else "成员、范围词或剂量不完整或有冲突。")
    fact.update(marker=marker, scope=[p for ev in herbs for p in ev])
    return fact


def _separate_unlocated(view, preserved):
    """A declaration without an ID or quote can share a fallback key with
    another one in the same card. Only split complete, disjoint member lists.
    Keep the sealed response and any pre-existing reviewed key untouched.
    """
    assigned, split = {}, {}
    for form in view["formulas"]:
        grouped = defaultdict(list)
        for row in form["rows"]:
            gid = row["candidate_group_id"]
            if gid and gid not in preserved:
                grouped[gid].append(row)
        for gid, rows in grouped.items():
            if any(not r.get("group") or r["group"].get("i") or
                   r["located_fields"].get("shared",{}).get("evidence") for r in rows):
                continue
            parts = defaultdict(list)
            for row in rows:
                parts[fingerprint(row["group"])].append(row)
            if len(parts)<2:
                continue
            ids = [r["candidate"].get("i") for r in rows]
            if not all(isinstance(i,str) and i for i in ids) or len(ids)!=len(set(ids)):
                continue
            if any(len(part)<2 or part[0]["group"].get("ids")!=[r["candidate"]["i"] for r in part]
                   for part in parts.values()):
                continue
            split[gid] = {}
            for token, part in parts.items():
                key = "share-"+fingerprint([gid,token])[:20]
                oids = [r["occurrence_id"] for r in part]
                assigned.update(dict.fromkeys(oids,key))
                split[gid][key] = oids
    if not assigned:
        return view
    def remap(row):
        key = assigned.get(row["occurrence_id"])
        return dict(row,candidate_group_id=key) if key else row
    tickets = []
    for ticket in view["review_tickets"]:
        groups = split.get(ticket.get("group_id"))
        if not groups:
            tickets.append(ticket)
            continue
        for key, oids in groups.items():
            tickets.append(dict(ticket, ticket_id="ticket-"+key,group_id=key,affected_rows=oids,
                                affected_count=len(oids),affected_edges=[oid+"/dose" for oid in oids],evidence=[]))
    return dict(view,formulas=[dict(f,rows=[remap(r) for r in f["rows"]]) for f in view["formulas"]],
                review_tickets=tickets)


def catalog(item, view, *, protected=frozenset(), corrections=frozenset(),
            preserve_groups=frozenset(), reviewed_groups=frozenset(), pinned_scopes=frozenset(),
            prior_reviews=frozenset()):
    view = _separate_unlocated(view, protected | preserve_groups | reviewed_groups)
    loc = Locations(item)
    facts, formulas, by_row, alias = {}, [], {}, {}
    for f in view["formulas"]:
        fid = f["entry_id"]
        title = fid+"/title"
        facts[title] = _subject(title, "title", fid, loc.locate(f["title_evidence"]))
        form = dict(id=fid, title=title, rows=[], attributes=[], continuation=f.get("continuation", False))
        formulas.append(form)
        groups = defaultdict(list)
        for row in f["rows"]:
            oid, links = row["occurrence_id"], row["candidate_edges"]
            fields, raw = row["located_fields"], row["candidate"]
            gid = row["candidate_group_id"]
            keys = {}
            for key, source, code in (("owner","herb","h"),("dose","dose","d"),("processing","processing","p"),
                                      ("condition","condition","c"),("operation","operation","op")):
                if key == "dose" and gid:
                    keys[key] = gid
                    alias[links["dose"]] = gid
                    alias[oid+"/shared"] = gid
                    groups[gid].append(row)
                    continue
                if key not in ("owner","dose") and source not in fields and not raw.get(code):
                    continue
                key_id = links.get(key, oid+"/"+key)
                ev = loc.locate(fields.get(source, {}).get("evidence", []))
                hint = _candidate(raw.get(code))
                deps = [title] if key == "owner" else [links["owner"]]
                risks = row["field_reasons"].get(source, [])
                facts[key_id] = _subject(key_id, key, fid, ev, deps=deps, oid=oid, hint=hint, risks=risks,
                                         variant=bool(raw.get("op") or raw.get("c")))
                keys[key] = key_id
            by_row[oid] = keys
            form["rows"].append(dict(id=oid, fields=keys, cross=row["cross_half_leaf"]))
        for gid, rows in groups.items():
            facts[gid] = _shared(fid, gid, rows, loc, modern=view.get("compiler_version")=="2.0")
        for a in f["attributes"] + f["pending_attributes"]:
            raw = a.get("candidate") or {}
            if not isinstance(raw, dict):
                raw = {}
            label = a.get("kind") or raw.get("k")
            ev = loc.locate(a["locations"])
            key = a["edge_id"]
            if key in facts:
                continue
            # Keep the precise atom as a hint even if only its surrounding
            # fragments could be located. Context must never become proof.
            atoms = raw.get("atoms") if isinstance(raw.get("atoms"), list) else []
            hint = next((a for a in atoms if isinstance(a, str) and
                         key == fid+"/pending/"+fingerprint([raw,a])[:16]), _candidate(raw.get("q")))
            facts[key] = _subject(key, "attribute", fid, ev, deps=[title],
                                  label=label if label in ATTRIBUTES else "其他",
                                  hint=hint, risks=[a["reason"]] if a.get("reason") else [],
                                  blocked="" if label in ATTRIBUTES else "属性类别无效。")
            facts[key]["context"] = loc.locate(a.get("context_locations", []))
            form["attributes"].append(key)
    tickets = []
    unplaced = {p["occurrence_id"]:_candidate(p.get("candidate", {}).get("h"))
                for p in view["unplaced"] if p.get("occurrence_id") and isinstance(p.get("candidate"),dict)}
    unplaced.update({r["id"]:r["herb"] for r in view.get("owner_candidates",())})
    for t in view["review_tickets"]:
        kind, fid, gid = t["risk_type"], t.get("formula_id"), t.get("group_id")
        keys = []
        if fid and kind == "title_boundary":
            keys = [fid+"/title"]
        elif gid in facts:
            keys = [gid]
        elif kind == "ingredient":
            keys = [v for oid in t["affected_rows"] for v in by_row.get(oid, {}).values() if v in facts]
        else:
            keys = [alias.get(k, k) for k in t["affected_edges"] if alias.get(k, k) in facts]
        ev = loc.locate(t["evidence"])
        if not keys:
            key = t["ticket_id"]
            keys = [key]
            hint = "、".join(unplaced[o] for o in t["affected_rows"] if unplaced.get(o))
            facts[key] = _subject(key, "issue", fid, [], value=hint, hint=hint,
                                  blocked="仅为待核线索，关联片段不能直接发布。")
            facts[key]["context"] = ev
        # A shared scope is one subject even if the model lists the same risk on every member.
        reasons = list(dict.fromkeys(_reason(r) for r in t["risk_reasons"]))
        tickets.append(dict(id=t["ticket_id"], kind=kind, label=_TYPES.get(kind,"原文复核"),
                            formula_id=fid, keys=list(dict.fromkeys(keys)), reasons=reasons,
                            codes=list(t["risk_reasons"]),
                            count=max(1,t["affected_count"]), high=t["priority"] == "high", evidence=ev))
    # A legacy correction can occupy text that the new rule would otherwise
    # attach. Keep that formula's original evidence catalog for event replay.
    keep = {facts[k]["formula_id"] for k in corrections if k in facts}
    legacy_forms = {facts[k]["formula_id"] for k in pinned_scopes if k in facts}
    attach_scopes(item, view, loc, facts, formulas, tickets, protected | keep, _subject,
                  preserve_groups=preserve_groups, legacy_forms=legacy_forms, prior_reviews=prior_reviews)
    restore_declarations(item, view, loc, facts, formulas, tickets,
                         protected | keep | preserve_groups | reviewed_groups)
    hold_uncertain_scopes(item, view, facts)
    for form in formulas:
        order = {}
        for row in form["rows"]:
            group = facts[row["fields"]["dose"]]
            if group["kind"]=="shared":
                group["group_number"] = order.setdefault(group["id"], len(order)+1)
    return facts, formulas, tickets
