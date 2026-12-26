"""Transient graph of current, anchored mentions. Never write to the release or QA stores."""
from __future__ import annotations

from collections import Counter
from extract.semantic_card.protocol import fingerprint


_ALLOWED = {"located", "verified", "published"}
_NAMES = {"dose":"剂量", "processing":"炮制", "condition":"条件", "operation":"加减"}
_LABELS = {"candidate":"已定位候选", "shared_candidate":"共享范围候选", "review":"归属或原图待核",
           "verified":"已核实", "published":"已发布"}


def _state(field, facts):
    fields = [field] + [facts[k] for k in field["dependencies"]]
    if all(f["text_verified"] and f["semantic_verified"] for f in fields):
        return "published" if all(f["publish_approved"] for f in fields) else "verified"
    if field["kind"] == "shared":
        return "shared_candidate"
    if any(f.get("risk_level") in ("high","medium") for f in fields):
        return "review"
    return "candidate"


def _contains(attribute, owner):
    """Require the exact same occurrence inside an anchored preparation passage."""
    return bool(owner["evidence"]) and all(
        any(a["leaf_ref"] == e["leaf_ref"] and a["leaf_start"] <= e["leaf_start"]
            and e["leaf_end"] <= a["leaf_end"] for a in attribute["evidence"])
        for e in owner["evidence"])


def build_semantic_graph(model, book_id, *, mode="occurrence", visibility="all", test_only=False):
    """Join using occurrence IDs, never by display spelling. No graph cache or inference."""
    if mode not in ("occurrence","canonical") or visibility not in ("all","verified","clear"):
        raise ValueError("unknown semantic graph view")
    facts = model["facts"] if model else {}
    tables = model["tables"]["formulas"] if model else []
    nodes, held, pages, links = {}, {}, {}, []
    canonical = mode == "canonical"

    def include(field):
        if (field["decision"] != "pending" or field["blocked"] or not field["value"].strip()
                or not field["evidence"] or field.get("image_only") or field.get("graph_hold")
                or not all(p["bbox"] and p["image_version"] for p in field["evidence"])):
            return False
        state = _state(field, facts)
        if visibility == "verified":
            return state in ("verified","published")
        return visibility == "all" or state not in ("shared_candidate","review")

    def evidence(field):
        status = _LABELS[_state(field, facts)]
        return [dict(p, subject=field["id"], book_id=book_id, field=field["label"],
                     formula_id=field["formula_id"], formula=facts[field["formula_id"]+"/title"]["value"],
                     status=status) for p in field["evidence"]]

    def node(identifier, kind, field):
        label = field["value"]
        marker = field.get("marker") or ""
        if field["kind"] == "shared" and not label.startswith(marker):
            label = marker + label
        if field["kind"] == "owner" and canonical:
            label = field.get("canonical") or label
            identifier = "herb-" + fingerprint([kind,label])[:24]
        if identifier not in nodes:
            nodes[identifier] = dict(id=identifier, label=label, type=kind, value=0, subject=field["id"],
                                     subjects=[], entry_ids=[], evidences=[], aliases=[], raw_ocr_values=[],
                                     state=_state(field, facts), page_ids=[], curated=False)
        result = nodes[identifier]
        if field["id"] not in result["subjects"]:
            result["subjects"].append(field["id"])
            if field["formula_id"] not in result["entry_ids"]:
                result["entry_ids"].append(field["formula_id"])
            result["evidences"].extend(evidence(field))
            for p in field["evidence"]:
                pages[p["page_id"]] = p["page_no"]
                if p["page_id"] not in result["page_ids"]:
                    result["page_ids"].append(p["page_id"])
            for spelling in (field["value"], field.get("canonical")):
                if spelling and spelling != label and spelling not in result["aliases"]:
                    result["aliases"].append(spelling)
            if field["value"] not in result["raw_ocr_values"]:
                result["raw_ocr_values"].append(field["value"])
            if result["state"] != _state(field, facts):
                result["state"] = "mixed"
        return identifier

    def connect(start, end, rel, parent, field, oid=None):
        state = _state(field, facts)
        fid = field["formula_id"]
        ev = evidence(field) + evidence(parent)
        # Collapsed names share a node, never the dose, processing, or evidence.
        links.append(dict(
            id="semantic-"+fingerprint([fid,oid,rel,field["id"]])[:24], source=start, target=end,
            relation=rel, state=state, status=_LABELS[state], subject=field["id"], curated=False,
            entry_id=fid, formula=facts[fid+"/title"]["value"], occurrence_id=oid,
            book_id=book_id, quote="".join(e["quote"] for e in field["evidence"]),
            evidences=ev, page_ids=list(dict.fromkeys(e["page_id"] for e in ev)),
            marker=field.get("marker",""), shared_members=field["members"],
            raw_ocr_values=[parent["value"],field["value"]]))
        nodes[start]["value"] += 1
        nodes[end]["value"] += 1

    for form in tables:
        fid = form["id"]
        title = facts[form["title"]]
        if not include(title):
            continue
        node(fid, "方剂", title)
        for row in form["rows"]:
            fields = row["fields"]
            oid, owner = row["id"], facts[fields["owner"]]
            if not include(owner):
                continue
            herb = node(oid, "药材", owner)
            connect(fid, herb, "药味归属" if row["variant"] else "组成", title, owner, oid)
            for part, kind in _NAMES.items():
                if part not in fields:
                    continue
                field = facts[fields[part]]
                state = row["states"][part]
                if field["kind"] == "shared" and (state not in _ALLOWED | {"scope"}
                        or oid not in field["members"] or field.get("graph_hold") or field.get("image_only")):
                    if field["decision"] == "pending":
                        held[field["id"]] = dict(subject=field["id"], entry_id=fid,
                            count=len(field["members"]), reason=field.get("graph_hold") or
                            field["blocked"] or "共享成员不完整或共同引文未定位。")
                    continue
                if state not in _ALLOWED and state != "scope":
                    continue
                if include(field):
                    target = node(field["id"], kind, field)
                    connect(herb, target, kind, owner, field, oid)
        for key in form["attributes"]:
            value = facts[key]
            if include(value):
                node(key, value["label"], value)
                connect(fid, key, value["label"], title, value)
        # A preparation can name herbs without assigning them to the base
        # prescription. Link only to its cited passage, never a dose or title.
        for mention in form.get("mentions", ()):
            owner = facts[mention["owner"]]
            if visibility != "all" or not include(owner):
                continue
            parents = [k for k in form["attributes"] if k in nodes
                       and facts[k]["label"] == mention["zone"] and _contains(facts[k], owner)]
            if len(parents) == 1:
                parent = parents[0]
                herb = node(mention["id"], "药材", owner)
                connect(parent, herb, mention["zone"]+"提及", facts[parent], owner, mention["id"])
    # A whole group can disappear from the table if every name is in a
    # preparation paragraph. Its reason must remain accessible.
    for key, field in facts.items():
        if (field["kind"] == "shared" and field["decision"] == "pending"
                and field["formula_id"] in nodes and field.get("graph_hold") and key not in held):
            held[key] = dict(subject=key,entry_id=field["formula_id"],count=len(field["members"]),
                             reason=field["graph_hold"])
    for n in nodes.values():
        n["status"] = _LABELS.get(n["state"], "多处出处，分别核实")
        n["note"] = n["status"]
        if canonical and n["type"] == "药材":
            n["note"] += f" · {len(n['entry_ids'])} 首方剂，{len(n['subjects'])} 处药味，各方剂量独立"
    badge = "当前抽取图谱 · " + {"verified":"仅已核实", "clear":"隐藏待核关系", "all":"含机器候选"}[visibility]
    if test_only:
        badge += " · 隔离测试库"
    stats = dict(node_count=len(nodes), edge_count=len(links),
                 relations=dict(Counter(t["relation"] for t in links)),
                 states=dict(Counter(t["state"] for t in links)), held_groups=len(held))
    return dict(source="semantic", scope="semantic", book_id=book_id, test_only=test_only,
                mode=mode, visibility=visibility, badge=badge, nodes=list(nodes.values()), links=links,
                page_ids=list(pages), page_numbers=pages, held=list(held.values()), stats=stats,
                disclaimer="包含古籍抽取候选，仅供核对原文。正式发布和已审核问答另行审批。")
