"""Replay server-authored decisions over a sealed 5.5 snapshot.

Glyph attestations go through 5.5 again. Semantic decisions and publication
remain a separate, version-bound overlay. No operation edits a model answer.
"""
from __future__ import annotations

from copy import deepcopy
import secrets

from fastapi import HTTPException

from app.semantic_auth import Operator
from app.semantic_db import current, database, now
from app.semantic_dose_scope import DoseGuard, bind_scope
from app.semantic_facts import catalog, _fresh, _value, _subject, ATTRIBUTES, shared_literal
from app.semantic_jobs import materialize
from app.semantic_source import Locations, snapshot, SourceError
from extract.deepseek_primary import replay, workbench_view
from extract.semantic_card.protocol import compact, fingerprint, parse


def _require(ok, message):
    if not ok:
        raise SourceError(message)


def _proof(fact):
    return fact["evidence"] + fact.get("scope", [])


def _status(f):
    state = {k:f[k] for k in ("value","text_verified","semantic_verified","publish_approved",
                               "decision","text_review","relation_review","approval","manual")}
    if f.get("image_review"):
        state["image_review"] = f["image_review"]
    if f.get("canonical"):
        state["canonical"] = f["canonical"]
    if f.get("ocr_marker"):
        state["marker"] = f["marker"]
    return state


def _overlap(left, right):
    return any(a["page_id"] == b["page_id"] and a["block_ref"] == b["block_ref"]
               and a["start"] < b["end"] and b["start"] < a["end"]
               for a in left for b in right)


class Review:
    def __init__(self, job, payload, view, events):
        self.job, self.payload, self.view = job, payload, view
        self.loc = Locations(payload["item"])
        self.dose_guard = DoseGuard(payload["item"], payload.get("compiler_version", "1.0"))
        # Preserve the original identifiers, literals and dependencies of pre-upgrade reviews.
        saved = [(row,parse(row["event"])) for row in events]
        legacy = [e for _,e in saved if not e.get("scope_version")]
        protected = {e["subject"] for e in legacy if not e["subject"].endswith("/owner")}
        corrections = {e["subject"] for e in legacy if e["action"] == "correct"}
        preserved = {e["subject"] for _,e in saved if e.get("scope_version")==1}
        # Do not change the scope, offsets or dependencies of earlier dose
        # decisions, even if the updated tracer can now find more members.
        pinned = {key for _,e in saved if e.get("scope_version",0)<5 and
                  (e["subject"].endswith("/dose") or e["subject"].startswith(("scope-","share-"))
                   or e["action"] in {"scope","correct","add_row","delete_row"})
                  for key in (e["subject"], *e.get("dependencies",{}))}
        # A dose already reviewed against the old reading must replay with the
        # same subject, quotation and membership, even after a server upgrade.
        prior_reviews = {key for _,e in saved if e.get("scope_version",0)<6
                         for key in (e["subject"], *e.get("ticket",{}).get("links",()))}
        options = dict(protected=protected, corrections=corrections, preserve_groups=preserved, pinned_scopes=pinned,
                       prior_reviews=prior_reviews,
                       reviewed_groups={e["subject"] for _,e in saved if e.get("scope_version")==2})
        self.facts, self.formulas, self.tickets = catalog(payload["item"], view, **options)
        # First validate the original receipt in materialize(). Re-run only the
        # local compiler, without rewriting a receipt or transferring approvals
        # to different text. Pin this choice using pre-upgrade events only.
        if payload.get("grounding_version", 1) == 1 and (
                payload.get("compiler_version") == "2.0" or any(
                    t["risk_type"]=="attribute" and "discontinuous_or_reversed" in t["risk_reasons"]
                    for t in view["review_tickets"])):
            previous = [e for _,e in saved if e.get("scope_version", 0) < 4]
            self._upgrade_grounding(previous, options)
        self.events, self.regions = [], {}
        self.confirmations = {}
        self.digest = job["digest"]
        for row, event in saved:
            _require(row["digest"] == fingerprint([self.digest, event])
                     and row["review_id"] == event["review_id"]
                     and row["request_id"] == event["request_id"], "审核日志不完整。")
            self.apply(event)
        _require(len(self.events) == job["revision"], "审核版本不匹配。")

    def _upgrade_grounding(self, previous, options):
        if any(e["action"] in {"scope", "correct"} for e in previous):
            return  # An edit may rely on a previously empty interval.
        current = workbench_view(replay(self.payload["item"], self.payload["responses"],
                                        stage="A6", compiler_version=self.payload.get("compiler_version", "1.0"),
                                        column_attributes=True))
        if any(current[k] != self.view[k] for k in ("dependency_version", "source_version")):
            return
        facts, forms, tickets = catalog(self.payload["item"], current, **options)
        for event in previous:
            key = event["subject"]
            if key not in facts or self.facts.get(key) != facts[key]:
                return
        self.view, self.facts, self.formulas, self.tickets = current, facts, forms, tickets

    def _descendants(self, key):
        changed = {key}
        while True:
            size = len(changed)
            for k, f in self.facts.items():
                if changed.intersection(f["dependencies"]):
                    changed.add(k)
            if len(changed) == size:
                return changed - {key}

    def _evidence(self, fact, *, image_only=False):
        for e in _proof(fact):
            _require(e == self.loc.resolve(e["leaf_ref"],e["leaf_start"],e["leaf_end"])
                     and e["bbox"] and e["image_version"], "文字或原图定位失效。")
        if image_only:
            _require(fact.get("image_only") and fact.get("scope") and fact["value"].strip(),
                     "未定位到可供核图的药味。")
        else:
            _require(fact["evidence"] and fact["value"].strip(), "没有可靠引文，无法核实。")
        if fact["kind"] == "shared":
            # A member must be before the range word, in reading order. An
            # intervening foreign owner or formula invalidates the whole claim.
            def bounds(e):
                index = self.loc.blocks[e["leaf_ref"]]["reading_order"]
                return (index,e["leaf_start"]), (index,e["leaf_end"])
            intervals = [bounds(e) for e in fact["scope"] + fact["evidence"]]
            _require(all(a[1] <= b[0] for a,b in zip(intervals,intervals[1:])),
                     "共享成员与范围词顺序有冲突，请先核对。")
            for other in self.facts.values():
                if (other["kind"] in {"owner","title"} and other["id"] not in fact["dependencies"]
                        and other["decision"] != "reject"
                        and any(intervals[0][0] <= bounds(e)[0] < intervals[-1][1] for e in other["evidence"])):
                    raise SourceError("共享范围包含其他方题或未列入的药味，请先核对。")

    def _dependency(self, fact):
        inputs = [self.view["dependency_version"],fact["id"],fact["value"],
                  _proof(fact),fact["members"],fact["dependencies"],
                  [_status(self.facts[k]) for k in fact["dependencies"]]]
        if fact.get("ocr_marker"):
            inputs.extend([fact["ocr_marker"],fact["marker"]])
        return fingerprint(inputs)

    def _shared_literal(self, group):
        if group.get("ocr_marker"):
            return self.dose_guard.corrected_literal(group)
        return shared_literal(_value(group["evidence"]), group["marker"], group["value"],
                              modern=self.dose_guard.syntax.modern)

    def _removed_row(self, field):
        oid = field.get("occurrence_id")
        return bool(oid and field["kind"] != "shared" and
                    self.facts[oid+"/owner"]["decision"] == "reject")

    def _correct(self, f, edit, *, strict=True):
        _require(f["kind"] not in {"issue","shared"} and not f.get("scope_id") and not f.get("ocr_marker"),
                 "请在共享工单调整成员，或在校勘页修正原文后重新生成。")
        a, z = edit["start"], edit["end"]
        _require(type(a) is int and type(z) is int and 0 <= a < z <= a+240, "请选择有效原文区间。")
        ev = []
        for ref, origin in self.loc.origins.items():
            if (origin["page_id"],origin["block_ref"]) != (edit["page_id"],edit["block_ref"]):
                continue
            x, y = max(a,origin["start"]), min(z,origin["end"])
            if x < y:
                ev.append(self.loc.resolve(ref,x-origin["start"],y-origin["start"]))
        ev.sort(key=lambda p:p["start"])
        _require(ev and ev[0]["start"] == a and ev[-1]["end"] == z
                 and _value(ev) == edit["quote"] and edit["quote"].strip(), "修订值必须与当前原文完全相符。")
        title = self.facts[f["formula_id"]+"/title"]
        def point(e, end=False):
            return (self.loc.blocks[e["leaf_ref"]]["reading_order"], e["leaf_end" if end else "leaf_start"])
        start, end = point(ev[0]), point(ev[-1], True)
        _require(title["evidence"], "方题尚未定位。")
        lo, hi = point(title["evidence"][0]), point(title["evidence"][-1], True)
        if f["kind"] == "title":
            _require(start < hi and lo < end, "方题修订必须与当前方题重叠。")
        else:
            _require(start >= hi, "请在本方范围内选择。")
        if f["kind"] in {"dose", "processing"}:
            owner = self.facts[f["occurrence_id"]+"/owner"]
            _require(owner["evidence"] and point(owner["evidence"][-1], True) <= start,
                     "请在该药名之后选择本味的剂量或炮制引文。")
        for other in self.facts.values():
            if other is f or not other["evidence"] or other["kind"] == "issue":
                continue
            p = point(other["evidence"][0])
            if other["kind"] == "title":
                _require(not (lo < p < end or start <= p < lo), "引文不能越过其他方题。")
            if other["decision"] == "reject" or (strict and self._removed_row(other)):
                continue
            if other["kind"] == "owner" and f["kind"] in {"dose","processing"}:
                _require(not point(owner["evidence"][0]) < p < end, "不能跨过其他药味修订剂量或炮制。")
            _require(not _overlap(ev,other["evidence"]), "该区间与其他字段重叠，请先处理冲突。")
        if f["kind"] in {"owner","dose","processing"}:
            _require(z-a <= 48, "单味字段范围过长。")
        if strict and f["kind"] == "owner":
            self._owner_bounds(f, ev)
            f.pop("canonical", None)
        # Only a direct dose can clear its own stale guard. Scope, ownership
        # and other structural holds must survive a manual text correction.
        recheck = (self.dose_guard.syntax.modern and f["kind"] == "dose"
                   and f["blocked"] and f["blocked"] == self.dose_guard.conflict(f, self.facts))
        f.update(value=edit["quote"],evidence=ev,manual=True,**_fresh())
        self._evidence(f)
        if recheck:
            reason = self.dose_guard.conflict(f, self.facts)
            _require(not reason, reason)
            f.update(blocked="", unresolved=False)

    def _owner_bounds(self, field, evidence):
        """A row insertion cannot silently redistribute a group's or neighbor's dose."""
        bounds = self.dose_guard.bounds
        a, z = bounds(evidence)
        if field["evidence"]:
            _require(_overlap(evidence, field["evidence"]),
                     "药名修订须与原药名重叠。更换药味请先移除原记录，再选取新药名。")
        for other in self.facts.values():
            if other["decision"] == "reject" or not other["evidence"]:
                continue
            if other["kind"] == "shared" and other.get("scope"):
                if field["id"] not in other["dependencies"]:
                    _require(z <= bounds(other["scope"])[0] or a >= bounds(other["evidence"])[1],
                             "该位置在另一个共享剂量范围内，请先核对该组。")
            if other["kind"] not in ("dose","processing"):
                continue
            owner = self.facts[other["occurrence_id"]+"/owner"]
            if not owner["evidence"] or owner["decision"] == "reject":
                continue
            if owner is field:
                _require(z <= bounds(other["evidence"])[0], "药名不能移到本味剂量或炮制之后。")
            elif bounds(owner["evidence"])[1] <= a < bounds(other["evidence"])[1]:
                raise SourceError("请勿把新药味插入其他药名及其剂量或炮制之间。")

    def _add(self, parent, event):
        """Anchor manually added subjects in exactly the same source as corrections."""
        op, fid = event["action"], parent["formula_id"]
        _require(parent["decision"] == "pending" and event.get("edit") and event["note"].strip(),
                 "请选取有效原文，并填写增补理由。")
        _require(parent["kind"] == ("owner" if op == "add_processing" else "title"),
                 "请从本方方题或指定药味发起增补。")
        form = next(f for f in self.formulas if f["id"]==fid)
        uid = "manual-" + event["review_id"]
        if op == "add_row":
            value = _subject(uid+"/owner","owner",fid,[],deps=[parent["id"]],oid=uid)
        elif op == "add_attribute":
            _require(event.get("label") in ATTRIBUTES, "请选择有效属性类别。")
            value = _subject(fid+"/"+uid,"attribute",fid,[],label=event["label"],deps=[parent["id"]])
        else:
            oid = parent["occurrence_id"]
            row = next(r for r in form["rows"] if r["id"]==oid)
            _require("processing" not in row["fields"], "已有炮制记录，请直接修订其引文。")
            value = _subject(oid+"/processing","processing",fid,[],deps=[parent["id"]],oid=oid)
        _require(value["id"] not in self.facts, "该条目已存在。")
        self._correct(value,event["edit"])
        value.update(original=value["value"], added=True)
        self.facts[value["id"]] = value
        if op == "add_row":
            dose = _subject(uid+"/dose","dose",fid,[],oid=uid,deps=[value["id"]])
            dose.update(context=value["evidence"],unresolved=True)
            self.facts[dose["id"]] = dose
            start = self.dose_guard.bounds(value["evidence"])[0]
            index = next((i for i,r in enumerate(form["rows"]) if
                          (ev:=self.facts[r["fields"]["owner"]]["evidence"])
                          and self.dose_guard.bounds(ev)[0] > start),len(form["rows"]))
            form["rows"].insert(index,dict(id=uid,fields=dict(owner=value["id"],dose=dose["id"]),
                cross=value["evidence"][0]["leaf_id"] != parent["evidence"][0]["leaf_id"],manual=True))
        elif op == "add_attribute":
            form["attributes"].append(value["id"])
        else:
            row["fields"]["processing"] = value["id"]
        return dict(id=value["id"],value=value["value"],label=value["label"],evidence=value["evidence"])

    def _regions(self, f, event):
        return [dict(review_id=event["review_id"]+"-"+str(i),source=event["source"],
                     operator=event["operator"],source_version=event["source_version"],
                     dependency_version=event["dependency_version"],page_id=e["leaf_id"],
                     block_ref=e["leaf_ref"],start=e["leaf_start"],end=e["leaf_end"],
                     text=e["quote"],bbox=e["bbox"],content_version=e["content_version"],
                     image_version=e["image_version"],scan_page_id=e["page_id"])
                for i,e in enumerate(_proof(f))]

    def _conflicts(self, f):
        for other in self.facts.values():
            if other is f or not other["publish_approved"]:
                continue
            if _overlap(f["evidence"], other["evidence"]):
                raise SourceError("该区间已批准给其他字段，请先处理重叠的归属。")

    def _adjust(self, f, event):
        trace = f.get("trace")
        _require(f["kind"]=="shared" and trace and not trace["fixed"] and not f["blocked"],
                 "该组没有可调整的连续范围，或原文明示了味数。")
        ids = event["members"]
        eligible = trace["eligible"]
        _require(event["note"].strip() and 2 <= len(ids) <= len(eligible)
                 and ids == eligible[-len(ids):] and ids != f["members"],
                 "请填写理由，保留从选定首味到末味的连续范围，至少两味。")
        form = next(form for form in self.formulas if form["id"] == f["formula_id"])
        bind_scope(f, ids, self.facts, form, self.tickets)
        f.update(manual=True, **_fresh())
        self._evidence(f)

    def apply(self, event, *, creating=False):
        f = self.facts.get(event["subject"])
        _require(f and event["operator"].strip() and event["job_id"] == self.job["job_id"]
                 and event["book_id"] == self.job["book_id"] and event["stamp"] == self.job["stamp"]
                 and event["source"] == ("isolated_test" if self.job["test_only"] else "local_reviewer")
                 and event["revision"] == len(self.events) and event["permission"] == "book_review"
                 and event["source_version"] == self.view["source_version"]
                 and event["dependency_version"] == self._dependency(f), "审核对象或版本已失效。")
        action, rid = event["action"], event["review_id"]
        if event.get("scope_version",0)>=4 and action in {
                "text","semantic","publish","correct","add_processing","add_row","add_attribute","scope","image"}:
            _require(f["decision"]=="pending" and not self._removed_row(f),
                     "该字段或药味已暂缓或移除，请先恢复。")
        if action == "delete_row":
            _require(f["kind"] == "owner" and f["decision"] != "reject", "请从现有药味移除记录。")
            action = "reject"
        before = _status(f)
        invalidated = []
        records = []
        addition = None
        if action == "correct":
            _require(event.get("edit") and event["note"].strip(), "请给出原文区间和修订理由。")
            self._correct(f, event["edit"], strict=event.get("scope_version",0)>=4)
        elif action in ("add_row","add_attribute","add_processing"):
            addition = self._add(f,event)
        else:
            _require(not event.get("edit"), "仅修订操作接受原文区间。")
        if action == "text" and f.get("scope_caution") and event.get("batch_action") == "confirm_group":
            _require(not self._confirm_blocked(f), "本组范围已变化，请重新检查。")
            f.update(blocked="", gap_confirmed=True)
        if (creating and f["kind"] in {"dose","shared"}
                and action in {"correct","text","semantic","publish"}):
            reason = self.dose_guard.conflict(f,self.facts,allow_gap_damage=bool(f.get("gap_confirmed")))
            _require(not reason, reason)
        if action in {"text","semantic","publish"}:
            _require(not f["blocked"], f["blocked"])
            self._evidence(f)
            if f["kind"] == "shared":
                _require(event["members"] == f["members"], "共享剂量必须核对完整且顺序一致的成员。")
                _require(self._shared_literal(f), "共同剂量或范围词不符。")
            else:
                _require(not event["members"], "单字段不能附带审批其他对象。")
        if action in {"semantic","publish"}:
            self._conflicts(f)
        if action in {"confirm_review", "reopen_review"}:
            # A person can finish any warning, even a coverage gap with no
            # recoverable quote. This never sets verification or approval bits.
            ticket_id = event["ticket_id"]
            if creating:
                from app.semantic_risks import receipt
                ticket = next((t for t in self.present()["tickets"] if t["id"] == ticket_id), None)
                _require(ticket and f["id"] in ticket["keys"], "复核项或关联字段已变化，请刷新。")
                _require((action=="confirm_review" and not ticket["resolved"]) or
                         (action=="reopen_review" and ticket.get("confirmed_review")),
                         "本项的复核状态已变化，请刷新。")
                event["ticket"] = receipt(ticket, self.facts)
            checked = event["ticket"]
            _require(ticket_id == checked["id"] and f["id"] in checked["keys"] and
                     all(k in self.facts for k in checked["links"]) and event["members"] == f["members"],
                     "复核项与当前记录不一致。")
            previous = self.confirmations.get(ticket_id)
            before["confirmed_review"] = previous["id"] if previous else None
            if action == "confirm_review":
                self.confirmations[ticket_id] = dict(id=rid, ticket=checked)
            else:
                _require(previous and previous["ticket"] == checked, "没有可撤销的复核确认。")
                del self.confirmations[ticket_id]
        elif action == "canonical":
            name = event.get("canonical","").strip()
            _require(f["kind"]=="owner" and f["decision"]=="pending" and name != f.get("canonical","")
                     and len(name)<=48 and all(c.isprintable() for c in name),
                     "请为有效药味填写不同的规范名，清空可恢复原名。")
            f["canonical"] = name
        elif action == "restore":
            _require(f["decision"] in ("reject","defer"), "本项尚未暂缓或移除。")
            occupied = list(f["evidence"])
            if f["kind"] == "owner" and f["evidence"]:
                self._owner_bounds(f, f["evidence"])
                occupied.extend(e for child in self.facts.values()
                                if child["id"]!=f["id"] and child["occurrence_id"]==f["occurrence_id"]
                                and child["decision"]!="reject" for e in child["evidence"])
            for k,other in self.facts.items():
                if k == f["id"] or other["decision"]=="reject" or self._removed_row(other):
                    continue
                if f["kind"]=="owner" and other["occurrence_id"]==f["occurrence_id"]:
                    continue
                if other["publish_approved"] or other.get("manual"):
                    _require(not _overlap(occupied,other["evidence"]), "原位置已被其他记录使用，请先核对。")
            f.update(**_fresh())
        elif action == "scope":
            before["members"] = list(f["members"])
            self._adjust(f,event)
        elif action == "image":
            # A visual attestation is deliberately separate from a literal
            # text receipt. It must never be accepted by the publication path.
            _require(f.get("image_only") and event.get("batch_action")=="confirm_group"
                     and event["members"] == f["members"], "本次核图与共享成员不一致。")
            _require(all(self.facts[k]["semantic_verified"] for k in f["dependencies"]),
                     "请先核对方题和成员。")
            reason = self._confirm_blocked(f)
            _require(not reason, reason)
            f.update(image_review=rid, decision="pending")
        elif action == "reset_image":
            _require(f.get("image_review") and event["members"]==f["members"], "核图状态已变化。")
            f.pop("image_review")
        elif action == "text":
            _require(not f["text_verified"], "本字段已核实字形。")
            records = self._regions(f, event)
            self.regions[rid] = records
            f.update(text_verified=True, text_review=rid, decision="pending")
        elif action == "semantic":
            _require(f["text_verified"] and not f["semantic_verified"], "请先独立核实本项文字。")
            _require(all(self.facts[k]["semantic_verified"] for k in f["dependencies"]
                         if f["kind"] != "shared" or k.endswith("/title")),
                     "请先核实对应方题及药味归属。")
            f.update(semantic_verified=True, relation_review=rid)
        elif action == "publish":
            _require(f["text_verified"] and f["semantic_verified"] and not f["publish_approved"],
                     "仅允许发布已独立核实字形和语义的字段。")
            _require(all(self.facts[k]["publish_approved"] for k in f["dependencies"]),
                     "请先发布方题及相关药味归属。")
            f.update(publish_approved=True, approval=rid)
        elif action == "revoke":
            _require(f["publish_approved"], "此项未发布。")
            f.update(publish_approved=False, approval=None)
        elif action in {"reject","defer"}:
            f.pop("image_review", None)
            if f.pop("gap_confirmed", None):
                f["blocked"] = f["scope_caution"]
            f.update(**_fresh())
            f["decision"] = action
        elif action != "correct" and not addition:
            raise SourceError("审核动作无效。")
        if f.get("ocr_marker") and action in {"reject","restore"}:
            _require(event["members"] == f["members"], "共享成员已变化，请刷新。")
            f["marker"] = f["ocr_marker"] if action=="reject" else "各"
            if f.get("trace"):
                form = next(form for form in self.formulas if form["id"]==f["formula_id"])
                bind_scope(f, f["members"], self.facts, form, self.tickets)
        if action in {"reject","defer","revoke","correct"}:
            for key in sorted(self._descendants(f["id"])):
                related = self.facts[key]
                if action == "revoke":
                    if related["publish_approved"]:
                        invalidated.append(key)
                    related.update(publish_approved=False,approval=None)
                else:
                    if related["text_verified"] or related.get("image_review"):
                        invalidated.append(key)
                        related.pop("image_review", None)
                        if related.pop("gap_confirmed", None):
                            related["blocked"] = related["scope_caution"]
                        related.update(**_fresh())
                    if f["kind"] == "owner" and related["kind"] == "shared":
                        related["scope"] = [p for member in related["members"]
                                            for p in self.facts[member+"/owner"]["evidence"]]
        if action in {"correct","scope","add_row","add_processing","add_attribute","reject","restore","defer","canonical"}:
            for tid, record in list(self.confirmations.items()):
                checked = record["ticket"]
                if (f["id"] in checked["links"] or
                        (action in {"add_row","add_attribute"} and checked["formula_id"] == f["formula_id"])):
                    invalidated.append(record["id"])
                    del self.confirmations[tid]
        details = dict(before=before, after=_status(f), evidence=_proof(f), regions=records,
                       invalidated=invalidated, dependencies={k:_status(self.facts[k]) for k in f["dependencies"]})
        if action in {"confirm_review", "reopen_review"}:
            details["after"]["confirmed_review"] = rid if action == "confirm_review" else None
        if addition:
            details["addition"] = addition
        if action == "scope":
            details["after"]["members"] = list(f["members"])
        if creating:
            event.update(deepcopy(details))
        else:
            _require(all(event.get(k) == value for k,value in details.items()), "审核证据发生变化。")
        self.digest = fingerprint([self.digest,event])
        self.events.append(event)

    def validate_regions(self):
        trusted = {r["review_id"]:r for f in self.facts.values() if f["text_verified"]
                   for r in self.regions[f["text_review"]]}
        if not trusted:
            return
        def verify_region(record):
            # Use only canonical records reconstructed from this job's persisted audit chain.
            expected = trusted.get(record.get("review_id"))
            if not expected or record != expected:
                return False
            origin = self.loc.origins[record["block_ref"]]
            return (record["scan_page_id"] == origin["page_id"]
                    and record["content_version"] == origin["content_version"]
                    and record["image_version"] == origin["image_version"]
                    and record["source_version"] == self.view["source_version"]
                    and record["source"] == ("isolated_test" if self.job["test_only"] else "local_reviewer"))
        result = replay(self.payload["item"],self.payload["responses"],stage="A6",
                        compiler_version=self.payload.get("compiler_version", "1.0"),
                        legacy_grounding=self.payload.get("grounding_version", 1) == 1,
                        verified_regions=list(trusted.values()),verify_region=verify_region,regions_only=True)
        _require(result["source_version"] == self.view["source_version"] and not result["rejected_verifications"]
                 and len(result["verified_regions"]) == len(trusted),
                 "核图回执与原始证据不符。")

    def _confirm_blocked(self, group):
        """The same checks drive the detail panel and the atomic write."""
        if group.get("image_review"):
            return "本组已按原图确认。"
        image = group.get("image_only", False)
        if group.get("pending_owner_ids") or (group["blocked"] and not image and not group.get("scope_caution")):
            return group["blocked"]
        members = group["members"]
        expected = [group["formula_id"]+"/title"] + [oid+"/owner" for oid in members]
        if (len(members) < 2 or len(set(members)) != len(members)
                or group["dependencies"] != expected or any(k not in self.facts for k in expected)):
            return "请先核对共享范围和药味。"
        deps = [self.facts[k] for k in expected]
        fields = [*deps, group]
        if all(f["semantic_verified"] for f in fields):
            return "本组已确认。"
        if any(f["decision"] != "pending" for f in deps) or group["decision"]!="pending":
            return "本组含暂缓或驳回的字段，请先单独处理。"
        if any(f["blocked"] for f in deps):
            return "方题或药名缺少可靠证据。"
        if not image and not self._shared_literal(group):
            return "共同引文缺少范围词或剂量。"
        try:
            for field in fields:
                self._evidence(field, image_only=image and field is group)
                if not field["semantic_verified"]:
                    self._conflicts(field)
        except SourceError as exc:
            return str(exc)
        if image:
            return self.dose_guard.member_conflict([f["evidence"] for f in deps[1:]])
        return self.dose_guard.conflict(group, self.facts, allow_gap_damage=bool(group.get("scope_caution")))

    def confirmation_steps(self, data):
        """Expand a click into existing, independently replayable field actions."""
        group = self.facts.get(data.subject)
        _require(group and group["kind"] == "shared" and not data.edit, "请从共享剂量进入整组确认。")
        _require(data.dependency_version == self._dependency(group), "共享范围已更新，请刷新。")
        _require(data.members == group["members"], "共享剂量必须核对完整且顺序一致的成员。")
        reason = self._confirm_blocked(group)
        _require(not reason, reason)
        groups = [group]
        if data.action == "confirm_formula_groups":
            _require(not group.get("image_only") and not group.get("scope_caution") and not group.get("ocr_marker")
                     and group["decision"]=="pending",
                     "核图确认只作用于当前组。")
            groups.extend(f for f in self.facts.values() if f["kind"] == "shared" and f is not group
                          and f["formula_id"] == group["formula_id"] and not f.get("image_only") and not f.get("scope_caution")
                          and not f.get("ocr_marker") and f["decision"]=="pending" and not self._confirm_blocked(f))
        # Keep the title first and don't confirm it again for the second group.
        order = dict.fromkeys(key for g in groups for key in [*g["dependencies"], g["id"]])
        steps = []
        for key in order:
            fact = self.facts[key]
            if fact.get("image_only"):
                steps.append((fact,"image"))
                continue
            if not fact["text_verified"]:
                steps.append((fact,"text"))
            if not fact["semantic_verified"]:
                steps.append((fact,"semantic"))
        _require(steps, "没有待确认的共享剂量。")
        return steps

    def shortcut(self, data):
        """Recompute the eligible subjects on the server. No client-supplied field list."""
        subject = self.facts.get(data.subject)
        _require(subject and not data.edit and data.members == subject["members"] and
                 data.dependency_version == self._dependency(subject), "审核对象或依赖关系已变化。")
        if data.action == "confirm_formula":
            form = next((f for f in self.present()["tables"]["formulas"] if f["title"]==data.subject), None)
            _require(form and form["confirmable"], "本方暂无可批量核实的字段，请先处理具体疑点。")
            order = form["confirmable"]
        else:
            _require(subject["kind"] not in ("issue","shared"), "请按整组或原文线索单独核对。")
            order = []
            def add(key):
                for required in self.facts[key]["dependencies"]:
                    add(required)
                if key not in order:
                    order.append(key)
            add(subject["id"])
        steps = []
        for key in order:
            field = self.facts[key]
            _require(field["decision"]=="pending" and not field.get("image_only") and not field["blocked"],
                     "含未定位、暂缓或已移除的字段，请先核实。")
            if not field["text_verified"]:
                steps.append((field,"text"))
            if not field["semantic_verified"]:
                steps.append((field,"semantic"))
            if data.also_publish and not field["publish_approved"]:
                steps.append((field,"publish"))
        _require(steps, "所选范围已经处理。")
        return steps

    def present(self):
        from app.semantic_tables import build_tables
        from app.semantic_risks import organize, confirmation_keys
        model = self.public()
        model["tables"] = build_tables(model, self.view)
        organize(model, self.payload["item"], self.confirmations)
        for form in model["tables"]["formulas"]:
            form["confirmable"] = confirmation_keys(form, self.facts)
        return model

    def public(self):
        for f in self.facts.values():
            f.pop("confirmed_reviews", None)
            f["dependency_version"] = self._dependency(f)
            if not f["blocked"] and (not f["evidence"] or not all(e["bbox"] for e in _proof(f))):
                f["blocked"] = "无可靠原文或图框，需补充证据。"
        for f in self.facts.values():
            if f["kind"] == "shared":
                f["confirm_blocked"] = self._confirm_blocked(f)
                f["can_confirm_group"] = not f["confirm_blocked"]
                f["confirm_mode"] = "image" if f.get("image_only") else "literal"
            if f["kind"] in {"dose","shared"}:
                # Confirmation alone does not override a changed member, an
                # intervening amount, or an image-only attestation.
                f["graph_hold"] = f["blocked"] or self.dose_guard.conflict(
                    f, self.facts, allow_gap_damage=bool(f.get("gap_confirmed") and f["semantic_verified"]))
                if f["kind"] == "shared" and not f["graph_hold"]:
                    if not f["semantic_verified"]:
                        f["graph_hold"] = f["confirm_blocked"]
                    try:
                        self._evidence(f)
                    except SourceError as exc:
                        f["graph_hold"] = str(exc)
        for t in self.tickets:
            members = [self.facts[k] for k in t["keys"]]
            t["resolved"] = all(f["semantic_verified"] or f.get("image_review") or f["decision"] == "reject"
                                for f in members)
            t["deferred"] = all(f["decision"] in ("defer","reject") for f in members)
        item = self.payload["item"]
        return dict(formulas=self.formulas, facts=self.facts, tickets=self.tickets, scans=item["scans"],
                    source_version=self.view["source_version"], dependency_version=self.view["dependency_version"],
                    audit=[{k:e[k] for k in ("review_id","subject","time","action","operator","source",
                                              "before","after","note","invalidated","addition","batch_id",
                                              "batch_action","ticket") if k in e} for e in self.events])


def project(job, payload, view, events):
    review = Review(job, payload, view, events)
    review.validate_regions()
    return review.present()


def _active(conn, bid, jid, operator):
    job = current(conn, bid)
    if (not job or job["job_id"] != jid or job["test_only"] != operator.test
            or snapshot(conn, bid)["stamp"] != job["stamp"]):
        raise HTTPException(409, "书籍、原图或候选版本已失效，请重新生成。")
    return job


def decide(bid, data, operator: Operator):
    """Compute outside the write transaction. CAS on job + revision + live sources."""
    quick = data.action in ("confirm_field","confirm_formula")
    _require(bool(data.ticket_id) == (data.action in {"confirm_review","reopen_review"}),
             "请选择具体的复核项。")
    _require(not data.also_publish or quick, "只有快捷核实操作可选择同步发布。")
    _require((not data.canonical or data.action=="canonical") and (not data.label or data.action=="add_attribute"),
             "操作与所提交字段不符。")
    # Preserve idempotency for requests saved before these optional fields existed.
    request = data.model_dump()
    for name in ("canonical", "label", "also_publish", "ticket_id"):
        if not request[name]:
            del request[name]
    request_hash = fingerprint(request)
    with database() as conn:
        job = _active(conn,bid,data.job_id,operator)
        rows = conn.execute("SELECT * FROM semantic_events WHERE job_id=? ORDER BY seq",(data.job_id,)).fetchall()
    payload, view = materialize(job)
    review = Review(job,payload,view,rows)
    for previous in review.events:
        if previous["request_id"] == data.request_id:
            _require(previous["request_hash"] == request_hash and previous["operator"] == operator.name,
                     "请求编号已被其他审核操作使用。")
            return dict(review_id=previous["review_id"],revision=job["revision"],reused=True)
    if data.revision != job["revision"] or data.source_version != view["source_version"]:
        raise HTTPException(409, "审核状态已更新，请刷新。")
    batch = quick or data.action in {"confirm_group", "confirm_formula_groups"}
    steps = review.shortcut(data) if quick else review.confirmation_steps(data) if batch else [(None, data.action)]
    # Build and validate every event before taking a write lock. The existing
    # publication projection requires separate text and semantic event IDs.
    records = []
    for index, (fact, action) in enumerate(steps):
        # A colon is excluded by the public request_id schema, so sub-IDs
        # cannot alias an independent request. A retry matches the first row.
        rid = data.request_id + (":"+str(index) if index else "")
        event = dict(request_id=rid, request_hash=request_hash, revision=len(review.events),
                     book_id=bid, job_id=job["job_id"], stamp=job["stamp"], review_id=secrets.token_hex(16),
                     operator=operator.name, source=operator.source, permission="book_review", time=now(),
                     subject=data.subject, source_version=data.source_version, dependency_version=data.dependency_version,
                     action=action, edit=data.edit.model_dump() if data.edit else None, note=data.note,
                     members=data.members, scope_version=6)
        if data.ticket_id:
            event["ticket_id"] = data.ticket_id
        if data.action == "canonical":
            event.update(canonical=data.canonical)
        if data.action == "add_attribute":
            event.update(label=data.label)
        if batch:
            event.update(subject=fact["id"], members=list(fact["members"]),
                         dependency_version=review._dependency(fact), batch_action=data.action,
                         batch_id=data.request_id, note=data.note or (
                             "确认本方可核实字段" if data.action=="confirm_formula" else
                             "确认字段及其前置归属" if data.action=="confirm_field" else
                             "人工核图确认本组，原文引文未定位，未发布" if action=="image" else
                             "一键确认本组" if data.action=="confirm_group" else "一键确认本方共享剂量"))
        review.apply(event, creating=True)
        records.append((event["review_id"],data.job_id,rid,compact(event),review.digest))
    review.validate_regions()
    with database(write=True) as conn:
        fresh = _active(conn,bid,data.job_id,operator)
        if fresh["revision"] != data.revision or fresh["digest"] != job["digest"]:
            raise HTTPException(409, "审核状态已更新，请刷新。")
        conn.executemany("INSERT INTO semantic_events(review_id,job_id,request_id,event,digest) VALUES(?,?,?,?,?)",
                         records)
        conn.execute("UPDATE semantic_jobs SET revision=revision+? WHERE job_id=?", (len(records), data.job_id))
    return dict(review_id=records[0][0], revision=len(review.events), reused=False, actions=len(records),
                added=(event.get("addition") or {}).get("id"), invalidated=event["invalidated"])
