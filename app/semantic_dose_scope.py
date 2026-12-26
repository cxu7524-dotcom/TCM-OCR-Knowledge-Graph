"""Conservative backward scopes over literal, ordered source intervals.

Never rewrite the model response. A range is a review subject, never a set of
approved scalar doses. All coordinates below are unnormalised Unicode offsets.
"""
from __future__ import annotations

from bisect import bisect_right
import re

from extract.deepseek_primary.anchors import NUMBERS, proof
from extract.deepseek_primary.assist import END, PASSAGE
from extract.semantic_card.layout import Layout, compact_literal
from extract.semantic_card.protocol import fingerprint

_NUM = r"[一二三四五六七八九十百千半兩两壹貳贰參叁肆伍陸陆柒捌玖拾佰\d]"
_LEGACY_UNIT = r"(?:毫升|千克|兩|两|錢|钱|分|釐|厘|枚|粒|箇|个|個|條|条|斤|升|合|寸|勺|丸|盞|杯|服|貼|帖|片|尺|碗|錠|铢|銖|克)"
_UNIT = _LEGACY_UNIT.replace("錢|钱", "錢|钱|銭")
_COUNT = rf"(?:(?:以[上前]|右|上)?\s*(?P<count>{_NUM}{{1,4}})\s*味(?:藥|药)?\s*[、，,]?\s*)?"
_LINK = r"\s*[、，,]?\s*"


class _DoseSyntax:
    """Keep the 1.0 spelling and suffix tests stable for already reviewed books."""

    def __init__(self, unit, *, modern):
        self.modern = modern
        part = rf"{_NUM}{{1,5}}\s*{unit}"
        amount = rf"{part}(?:\s*{part}){{0,3}}(?:\s*半)?"
        self.marked = re.compile(_COUNT + rf"各\s*(?P<amount>{amount})")
        self.previous = re.compile(rf"(?P<amount>{amount})[\s、，,；;）)】。]*$")
        self.tail = re.compile(rf"\s*(?:[?#？＃□■�]|{_NUM}{{1,5}}\s*(?:{unit}|[?#？＃□■�]|$))")
        self.collective = re.compile(rf"(?:各|共(?:計|计)?|合(?:計|计)?|總計|总计)\s*(?:{amount})?")
        self.quantity = re.compile(amount)
        prefix = "[已以己巳]" if modern else "[已以己]"
        self.intro = rf"(?:(?:{prefix}\s*上|右|上)\s*[、，,]?\s*)?{_COUNT}"
        self.with_intro = re.compile(self.intro + rf"各\s*(?P<amount>{amount})")
        # Only an anchored ingredient-list occurrence is eligible for this
        # reading. Keep the OCR spelling and every coordinate in the match.
        self.ocr_each = re.compile(self.intro + rf"(?P<ocr_marker>名)\s*(?P<amount>{amount})")
        self.postposed = re.compile(self.intro + rf"(?P<amount>{amount}){_LINK}各")
        self.declaration = re.compile(self.intro + rf"(?:(?P<pre>[各俱均]){_LINK}(?P<after>{amount})|"
                                      rf"(?P<before>{amount}){_LINK}(?P<post>[各俱均]))")
        self.total = re.compile(r"(?:共|合|總|总)(?:計|计)?\s*" + amount)

    def comparable(self, value):
        if self.modern:
            return compact_literal(value).translate(str.maketrans("两钱銭", "兩錢錢"))
        return "".join(value.split()).translate(str.maketrans("两钱", "兩錢"))


_SYNTAX = {"1.0": _DoseSyntax(_LEGACY_UNIT, modern=False), "2.0": _DoseSyntax(_UNIT, modern=True)}
_BROKEN = re.compile(r"[\#＃□■�?？]|缺字|闕文|殘缺")
_DELIMITERS = re.compile(r"[\s、，,（）()【】〔〕·]+")
# Only entire, unambiguous preparation terms may bridge two medicine names.
_NEW_PREPARATION = re.compile(r"去[葉叶土]|灸")
_PREPARATION = re.compile(r"(?:去(?:蘆頭|芦头|蘆皮|芦皮|粗皮|麄皮|穰|瓤|皮|心|核|毛|蘆|芦|節|节|根|梗|蒂|殼|壳|白|苗|葉|叶|土)|"
                          r"(?:微|酒|醋|蜜|鹽|盐|麩|麸|生薑汁|生姜汁|薑汁|姜汁)?(?:炒|炙|炮|焙|浸|製|制|煨|洗|研|蒸|煅|切|搗|捣)"
                          r"(?:黃|黄|香|熟|乾|干|淨|净|令黃|令黄|末|碎)?)*")
_QUALIFIER = re.compile(r"若|如遇|倘|或加|加減|加减|則加|则加|主治|每[次服用]|服法|制法")
_RISK = {"source_review", "title_source_review", "composition_unresolved"}
_EMPTY = ("?", "-", "", None)
MARKER_RISK = "剂量前的「名」已按「各」读取，请优先核对原字及共享范围。"


def _plain(gap):
    return bool(_PREPARATION.fullmatch(_DELIMITERS.sub("", gap)))


# A complete intervening processing phrase is part of the preceding herb.
# Match the entire gap, including the source spelling of 炙, without editing
# the OCR text. Unknown words, a dose or an unlocated herb still stop a trace.
_BRIDGE = re.compile(
    r"(?:去皮尖|去木|去裙|去皮[臍脐]|炮去皮[臍脐]|去裙(?:米)?醋[炙𬉹]|"
    r"(?:酒|蜜|酥|醋|米醋)?[炙𬉹]|[湯汤]泡七次|[麩麸塩鹽盐㣲]炒|"
    r"蛤(?:粉炒|炒粉)|炒另研|水浸去皮焙|不見火|不见火)"
)
_HANDFUL = re.compile(rf"{_NUM}{{1,4}}\s*(?:[大小]\s*)?握")
_METHOD = re.compile(r"[右上](?:作|用|為|爲|为|剉|銼|锉)|每服|每用|服法|制法|用法")


def _bridge(gap, *, extended):
    return _plain(gap) or bool(extended and _BRIDGE.fullmatch(_DELIMITERS.sub("", gap)))


def _range(layout, evidence):
    spans = [layout.point(e) for e in evidence]
    if spans and all(a[1] == b[0] for a,b in zip(spans,spans[1:])):
        return spans[0][0], spans[-1][1]
    return None


def _row_span(layout, row, name):
    return _range(layout, row["located_fields"].get(name, {}).get("evidence", []))


def _safe(row):
    raw = row["candidate"]
    trouble = {reason for field in ("herb","owner","role","composition")
               for reason in row["field_reasons"].get(field, [])}
    name = row["located_fields"]["herb"]["value"]
    return (not (raw.get("op") or raw.get("c") or raw.get("d") in ("!", "~"))
            and name and not _BROKEN.search(name) and not trouble - _RISK)


def _dangling_reference(row):
    """A window can return @G1 on every row but omit the group dictionary."""
    ref = row["candidate"].get("d")
    reasons = set(row["field_reasons"].get("dose", ()))
    return (isinstance(ref, str) and re.fullmatch(r"@G[1-9]\d*", ref)
            and row.get("candidate_group_id") and not row.get("group")
            and not row["field_reasons"].get("members")
            and "invalid_group_id" in reasons and
            reasons <= _RISK | {"invalid_group_id", "reverse_conflict", "unresolved_reference"})


def _claim(layout, row, match, *, extended=False):
    """A row may be missing a scalar, or cite precisely this same occurrence."""
    span = _row_span(layout, row, "dose")
    if span:
        # A short literal at the same anchor may omit the second unit or 半.
        a,z = span
        marker = match.groupdict().get("ocr_marker") or "各"
        return (a in {match.start("amount"), match.start(), layout.raw.index(marker, *match.span())}
                and match.start("amount") < z <= match.end())
    # A group reference is not a competing individual dose. It still has to
    # agree with the declared group, its members and the new literal below.
    claim = row["candidate"].get("d")
    group = row.get("group") or {}
    return (claim in _EMPTY or (extended and _dangling_reference(row)) or
            (row.get("candidate_group_id") and group.get("i") and claim == "@"+str(group["i"])))


# The locator can fail when OCR splits the marker from its amount, when
# whitespace differs, or when a reply cites a whole column as one segment.
# Member/order, condition and conflicting claims must remain blocking.
_LOCATOR_ERRORS = {
    "quote_absent", "wrong_location", "value_not_in_quote", "ambiguous",
    "invalid_block", "invalid_segment", "invalid_occurrence", "citation_format",
    "discontinuous_or_reversed", "quote_ambiguous",
}
_RECOVERABLE = {"group_"+key for key in _LOCATOR_ERRORS} | {
    "scope_word_not_in_quote", "group_scope_not_proven", "group_source_review",
    "group_scope_requires_review",
}


def _consistent_declaration(rows, *, corrected=False):
    """Recover a failed citation, never a conflicting or incomplete member list."""
    group = rows[0].get("group") or {}
    ids = [r["candidate"].get("i") for r in rows]
    if (not all(isinstance(i,str) and i for i in ids) or len(set(ids))!=len(ids)
            or group.get("ids")!=ids or any(r.get("group")!=group for r in rows)):
        return False
    allowed = _LOCATOR_ERRORS | _RISK
    if corrected:
        allowed = allowed | {"model_uncertain"}
    for r in rows:
        issues = r["field_reasons"]
        if (set(issues.get("members", ())) - _RECOVERABLE or
                set(issues.get("dose", ())) - allowed):
            return False
    return True


def _relocatable(rows, match, syntax):
    if not _consistent_declaration(rows, corrected=match.re is syntax.ocr_each):
        return False
    # The marker must follow the last herb directly (aside from preparation)
    # and be the only such expression before the next herb / formula.
    return not syntax.marked.search(match.string, match.end(), match.endpos)


def _count(word):
    return int(word) if word.isdecimal() else NUMBERS.get(word,0)


def _window_overlap(layout, rows, facts, match):
    """One window declared the complete list. The overlap kept just the last
    herb in another window. Equal dose text by itself never identifies a group.
    """
    first, last = rows[0], rows[-1]
    head, tail = first["candidate_group_id"], last["candidate_group_id"]
    full, single = first.get("group") or {}, last.get("group") or {}
    ids = [r["candidate"].get("i") for r in rows]
    if (not head or not tail or head == tail or len(ids)<3 or not full.get("i")
            or not all(isinstance(i,str) and i for i in ids) or len(set(ids))!=len(ids)
            or full.get("ids")!=ids or single.get("ids")!=ids[-1:]
            or single.get("i")!=full["i"] or any(g.get("m")!="各" or not isinstance(g.get("v"),str)
              or "".join(g["v"].split())!="".join(match["amount"].split()) for g in (full,single))):
        return None
    for gid in (head,tail):
        members = [r["occurrence_id"] for r in rows if r["candidate_group_id"]==gid]
        if facts[gid]["members"]!=members or not facts[gid]["blocked"]:
            return None
    if facts[tail]["members"] != [last["occurrence_id"]]:
        return None
    for r in rows:
        gid = r["candidate_group_id"]
        if not gid:
            if r["candidate"].get("d") not in _EMPTY or _row_span(layout,r,"dose"):
                return None
            continue
        issues = r["field_reasons"]
        allowed = _RECOVERABLE if gid==head else _RECOVERABLE | {"invalid_group_schema","group_member_ids"}
        if (r.get("group") != (full if gid==head else single)
                or r["candidate"].get("d") != "@"+str(full["i"])
                or _row_span(layout,r,"dose") != match.span("amount")
                or set(issues.get("members",())) - allowed
                or set(issues.get("dose",())) - _RISK - {"same_amount_different_relations"}
                or "same_amount_different_relations" not in issues.get("dose",())):
            return None
    return head


def _trace(layout, rows, spans, end, match, title_end, *, extended=False):
    syntax = _SYNTAX[layout.compiler_version]
    raw = layout.raw
    count = match["count"]
    limit = _count(count) if count else None
    if limit is not None and not 2 <= limit <= min(end+1,256):
        return
    # A second numeral immediately after the match can be an unfinished dose.
    if syntax.tail.match(raw, match.end()):
        return
    stop = match.start()
    start = end
    prior = None
    for index in range(end,-1,-1):
        a,z = spans[index]
        gap = raw[z:stop]
        # OCR can read 炙 as 灸. Only bridge that exact gap for an already
        # declared member; keep the original glyph and processing unverified.
        declared_prep = (rows[index].get("candidate_group_id")
                         and _DELIMITERS.sub("", gap) in {"蜜灸", "灸"})
        if not _bridge(gap, extended=extended) and not declared_prep:
            # A postposed marker (半兩各) belongs to the earlier group.
            if extended and index < end and not _BROKEN.search(gap):
                # The preceding row may have an explicitly anchored count
                # outside the common weight units. Do not assign it again.
                pt = _row_span(layout,rows[index],"dose")
                if (pt and z <= pt[0] < pt[1] <= stop and _HANDFUL.fullmatch(raw[slice(*pt)])
                        and not rows[index].get("candidate_group_id") and _safe(rows[index])
                        and _bridge(raw[z:pt[0]],extended=True) and not _DELIMITERS.sub("",raw[pt[1]:stop])):
                    boundary = "在上一处独立剂量「"+raw[slice(*pt)]+"」后停止回溯。"
                    break
                prev = syntax.declaration.search(gap)
                if (prev and prev["post"] and not gap[prev.end():].strip()
                        and _bridge(gap[:prev.start()], extended=True)):
                    boundary = "在上一组共同剂量「"+prev[0].strip()+"」后停止回溯。"
                    break
            previous = syntax.previous.search(gap)
            if (not previous or index == end or _BROKEN.search(gap) or
                    END.search(gap) or PASSAGE.search(gap) or _QUALIFIER.search(gap)):
                return
            boundary = "在上一处剂量「"+previous["amount"]+"」后停止回溯。"
            if _plain(gap[:previous.start()]) and _safe(rows[index]):
                prior = index, (z+previous.start("amount"), z+previous.end("amount"))
            break
        row = rows[index]
        if not _safe(row) or not _claim(layout,row,match,extended=extended):
            return
        start, stop = index, a
        if limit is not None and end-start+1 == limit:
            boundary = "原文明示"+count+"味，按紧邻范围词的药味计数。"
            break
    else:
        prefix = raw[title_end:stop]
        if _QUALIFIER.search(prefix) or END.search(prefix) or PASSAGE.search(prefix) or _BROKEN.search(prefix):
            return
        boundary = "回溯至本方首条已定位药味，连续药味间未见其他明确剂量。"
    if limit is not None and end-start+1 != limit:
        return
    if 2 <= end-start+1 <= 256:
        return start, boundary, prior


def bind_scope(group, members, facts, form, tickets):
    """Rebind one suffix atomically. Excluded mentions have no publishable dose."""
    keys = {row["id"]:row["fields"] for row in form["rows"]}
    # Retain the reviewed member list for the audit trail and optional restore,
    # but remove every derived dose link when the user keeps the original 名.
    selected = set() if group["decision"] == "reject" else set(members)
    for oid in group["trace"]["eligible"]:
        keys[oid]["dose"] = group["id"] if oid in selected else oid+"/dose"
    group.update(members=list(members),dependencies=[form["title"]]+[m+"/owner" for m in members],
                 scope=[p for m in members for p in facts[m+"/owner"]["evidence"]])
    for ticket in tickets:
        if ticket["kind"]=="shared_dose" and group["id"] in ticket["keys"]:
            ticket.update(count=len(members), evidence=group["evidence"])


def _pending(dose, owner, reason):
    if not dose["evidence"]:
        dose.update(unresolved=True, context=owner["evidence"])
        if reason not in dose["risks"]:
            dose["risks"].append(reason)


class DoseGuard:
    """Check the selected source interval, including manual edits and legacy decisions."""

    def __init__(self, item, compiler_version='1.0'):
        self.syntax = _SYNTAX[compiler_version]
        self.raw = "".join(b["text"] for b in item["blocks"])
        self.offsets = {}
        offset = 0
        for b in item["blocks"]:
            self.offsets[b["block_ref"]] = offset
            offset += len(b["text"])

    def bounds(self, ev):
        return (self.offsets[ev[0]["leaf_ref"]] + ev[0]["leaf_start"],
                self.offsets[ev[-1]["leaf_ref"]] + ev[-1]["leaf_end"])

    def corrected_literal(self, f):
        """Validate a single original 名 + complete amount, never a rewritten receipt."""
        match = self.syntax.ocr_each.fullmatch("".join(e["quote"] for e in f["evidence"]))
        return (self.syntax.modern and f.get("ocr_marker") == "名" and f.get("marker") == "各"
                and match is not None and "".join(match["amount"].split()) == f["value"])

    def member_conflict(self, members, *, allow_gap_damage=False):
        spans = [self.bounds(ev) for ev in members]
        for (_,end),(a,_) in zip(spans,spans[1:]):
            gap = self.raw[end:a]
            if (end > a or self.syntax.quantity.search(gap) or _QUALIFIER.search(gap) or END.search(gap)
                    or (_BROKEN.search(gap) and not allow_gap_damage)):
                return "共享范围内另有剂量、文字缺损或归属边界。"
        return ""

    def conflict(self, f, facts, *, allow_gap_damage=False):
        if not f["evidence"]:
            return ""
        lo, hi = self.bounds(f["evidence"])
        if self.syntax.modern:
            # The evidence may end before the final 半 or a second unit. Do not
            # consume the first character of an independently anchored 半夏.
            after = re.match(r"\s*半", self.raw[hi:])
            if after and not any(k["kind"] == "owner" and k["evidence"] and
                                 self.bounds(k["evidence"])[0] == hi + after.end() - 1
                                 for k in facts.values()):
                return "剂量末尾可能漏了半字，请核对完整引文。"
            if self.syntax.tail.match(self.raw, hi):
                return "剂量可能被截断或含有缺字，请核对原文。"
        if f["kind"] == "dose":
            owner = facts[f["occurrence_id"]+"/owner"]["evidence"]
            if not owner:
                return "未找到对应药味。"
            _, start = self.bounds(owner)
            # Never count the 合 in 百合 as a collective marker.
            if any(m.end() > lo for m in self.syntax.collective.finditer(self.raw, start, hi)):
                return "原文涉及共享或合计剂量，不能按单味批准。请核对范围。"
            return ""
        if f["kind"] != "shared":
            return ""
        if self.syntax.modern:
            # An intact citation can still contain a shortened model value:
            # q=各一錢半, v=一錢. Checking characters after q cannot detect this.
            amounts = list(self.syntax.quantity.finditer(self.raw, lo, hi))
            if len(amounts)>1 or (amounts and
                    self.syntax.comparable(amounts[0][0]) != self.syntax.comparable(f["value"])):
                return "剂量与共同引文中的完整数值不一致，请核对原文。"
        if f.get("marker") in ("共", "合", "共計", "共计", "合計", "合计", "總計", "总计"):
            return "合计量不能分配为每味剂量。"
        members = [facts[oid+"/owner"]["evidence"] for oid in f["members"]]
        if not members or not all(members):
            return "共享成员定位不完整。"
        reason = self.member_conflict(members, allow_gap_damage=allow_gap_damage)
        if reason:
            return reason
        if f.get("marker") == "各":
            # The model may quote only 各八分 while omitting an adjacent count.
            start = self.bounds(members[-1])[1]
            pattern = self.syntax.ocr_each if f.get("ocr_marker") else self.syntax.marked
            m = pattern.search(self.raw, start, hi)
            if f.get("ocr_marker") and (not self.corrected_literal(f) or not m or m.span() != (lo,hi)):
                return "原字、剂量或改正位置与原文不一致。"
            if m and self.syntax.tail.match(self.raw, m.end()):
                return "共同剂量可能被截断或含有缺字，请核对原文。"
            if m and m["count"] and _count(m["count"]) != len(members):
                return "共享成员数与原文明示的味数不一致。"
            if m and (self.syntax.quantity.search(self.raw[start:m.start()]) or _BROKEN.search(self.raw[start:m.start()])):
                return "共同引文与末味之间有其他剂量或缺字。"
        return ""


def _untraced_marker(layout, loc, match, row, field, form, tickets):
    """Surface a legible dose marker even when there is no provable member list."""
    oid = row["occurrence_id"]
    if field.get("trace") or field.get("scope_id"):
        return
    amount = "".join(match["amount"].split())
    if field["kind"]=="shared":
        if (field["members"][-1]!=oid or field["marker"] not in ("各","名")
                or not isinstance(field["value"],str) or "".join(field["value"].split())!=amount):
            return
    elif field["evidence"] and not _claim(layout,row,match,extended=True):
        return
    ev = loc.locate(proof(layout,match.span()))
    field.update(ocr_marker="名", marker="各", original=match[0], evidence=ev, value=amount,
                 blocked="共享范围尚未确定，仅核对范围字，不分配剂量。",
                 risks=[MARKER_RISK]+field["risks"])
    ids = field["members"] or [oid]
    _ticket(tickets, form, field, ids, filled={oid+"/dose"} if row["candidate"].get("d") in _EMPTY else set())
    for t in tickets:
        if t["kind"]=="shared_dose" and field["id"] in t["keys"]:
            t["evidence"] = ev


def attach_scopes(item, view, loc, facts, formulas, tickets, protected, subject, *,
                  preserve_groups=frozenset(), legacy_forms=frozenset(), prior_reviews=frozenset()):
    """Attach a version-bound proposal only after all original facts are built."""
    guard = DoseGuard(item, view.get("compiler_version", "1.0"))
    for key,f in facts.items():
        if f["kind"] in ("dose","shared") and key not in protected and not f["blocked"]:
            reason = guard.conflict(f,facts)
            if reason:
                # A defect *between* the cited names is a warning at manual
                # confirmation. Preserve every other structural check.
                if f["kind"]=="shared" and not guard.conflict(f,facts,allow_gap_damage=True):
                    f["scope_caution"] = "药名之间有残损标记。请核对全部成员及剂量，确认后按本组记录。"
                f.update(blocked=reason,unresolved=f["kind"]=="dose")
    read_ming = guard.syntax.modern and item.get("source_type") == "ocr" and "名" in guard.raw
    if "各" not in guard.raw and not read_ming:
        return
    layout = Layout(item, compiler_version=view.get("compiler_version", "1.0"))
    titles = {f["entry_id"]:_range(layout,f["title_evidence"]) for f in view["formulas"]}
    starts = sorted(p[0] for p in titles.values() if p) + [len(layout.raw)]
    for source,form in zip(view["formulas"],formulas,strict=True):
        fid = form["id"]
        extended = guard.syntax.modern and fid not in legacy_forms
        title = titles[fid]
        rows = source["rows"]
        if not title or not rows or fid in protected:
            continue
        spans = [_row_span(layout,r,"herb") for r in rows]
        bound = starts[bisect_right(starts,title[0])]
        if (not all(spans) or spans[0][0]<title[1] or spans[-1][1]>bound or
                any(a[1]>b[0] for a,b in zip(spans,spans[1:]))):
            continue
        keys = [r["fields"] for r in form["rows"]]
        readings = {}
        number = 0
        for end,(_,z) in enumerate(spans):
            right = spans[end+1][0] if end+1<len(rows) else bound
            # A separate “各” inside the method (e.g. 右用…另入…各一分)
            # neither invalidates nor supplies the ingredient list's dose.
            if extended and (method := _METHOD.search(layout.raw,z,right)):
                right = method.start()
            marker_pattern = guard.syntax.with_intro if extended else guard.syntax.marked
            match = marker_pattern.search(layout.raw,z,right)
            if not match and extended and read_ming:
                match = guard.syntax.ocr_each.search(layout.raw,z,right)
                if match:
                    # A name such as 別名一錢散 is not an ingredient-list reading.
                    if (not _bridge(layout.raw[z:match.start()],extended=True)
                            or guard.syntax.quantity.search(layout.raw,match.end(),right)
                            or guard.syntax.tail.match(layout.raw,match.end(),right)):
                        continue
                    if keys[end]["dose"] not in prior_reviews | protected | preserve_groups:
                        readings[end] = match
            if not match and extended and _dangling_reference(rows[end]):
                match = guard.syntax.postposed.search(layout.raw,z,right)
                if match and guard.syntax.postposed.search(layout.raw,match.end(),right):
                    continue
            if not match:
                continue
            corrected = match.re is guard.syntax.ocr_each
            result = _trace(layout,rows,spans,end,match,title[1],extended=extended)
            if not result:
                continue
            start,boundary,prior = result
            subset = rows[start:end+1]
            ids = [r["occurrence_id"] for r in subset]
            old = {r["candidate_group_id"] for r in subset} - {None}
            if corrected and (old & prior_reviews or any(oid+"/dose" in prior_reviews for oid in ids)):
                readings.pop(end,None)
                continue
            merged = (_window_overlap(layout,subset,facts,match) if extended and len(old)==2 else None)
            if ((len(old)>1 and (not merged or old.intersection(protected | preserve_groups)))
                    or any(oid+"/dose" in protected or oid+"/owner" in protected for oid in ids)):
                continue
            previous = facts[merged or next(iter(old))] if old else None
            recovered = bool(previous and previous["blocked"])
            reference = False
            if previous and not merged:
                old_ids = previous["members"]
                dose = previous["value"]
                if (previous["id"] in protected or old_ids!=ids[-len(old_ids):]):
                    continue
                # No amount can be borrowed from a neighbouring group. When a
                # response omits its declaration, require the entire same-name
                # run to match the independently traced source interval exactly.
                reference = (extended and old_ids==ids and not previous["marker"] and not dose
                             and all(_dangling_reference(r) for r in subset)
                             and len({r["candidate"]["d"] for r in subset}) == 1)
                if not reference and (not (previous["marker"]=="各" or corrected and previous["marker"]=="名")
                        or not isinstance(dose, str)
                        or "".join(dose.split()) != "".join(match["amount"].split())):
                    continue
                if recovered and reference:
                    if guard.syntax.marked.search(layout.raw,match.end(),right):
                        continue
                elif recovered:
                    declared = subset[-len(old_ids):]
                    # A single last herb sometimes carries the entire citation.
                    # Require the same raw dose at that occurrence, a specific
                    # singleton schema error, and no competing earlier claims.
                    last = declared[-1]
                    issues = set(last["field_reasons"].get("members", ()))
                    single = (extended and len(old_ids)==1 and "group_member_ids" in issues
                              and issues <= _RECOVERABLE | {"invalid_group_schema","group_member_ids"}
                              and (last.get("group") or {}).get("ids")==[last["candidate"].get("i")]
                              and _row_span(layout,last,"dose")==match.span("amount")
                              and not guard.syntax.marked.search(layout.raw,match.end(),right))
                    if not single and not _relocatable(declared,match,guard.syntax):
                        continue
                    if old_ids != ids and (not extended or (len(old_ids)<2 and not single) or any(
                            r["candidate"].get("d") not in _EMPTY for r in subset[:-len(old_ids)])):
                        continue
            # A prior decision must replay against the original evidence,
            # including when it deferred or rejected an unresolved group.
            if preserve_groups:
                covered = layout.raw[spans[start][0]:match.start()]
                new_scope = (recovered or (previous and previous["value"]!=match["amount"])
                             or _NEW_PREPARATION.search(_DELIMITERS.sub("",covered)))
                if new_scope and ((previous and previous["id"] in preserve_groups)
                                  or any(oid+"/dose" in preserve_groups for oid in ids)):
                    continue
                if prior and keys[prior[0]]["dose"] in preserve_groups:
                    prep = layout.raw[spans[prior[0]][1]:prior[1][0]]
                    if new_scope or _NEW_PREPARATION.search(_DELIMITERS.sub("",prep)):
                        prior = None
            # Every member, including those inferred, must have a literal image anchor.
            evidence = loc.locate(proof(layout,match.span()))
            if not all(p["bbox"] and p["image_version"] for ev in
                       [evidence]+[facts[oid+"/owner"]["evidence"] for oid in ids] for p in ev):
                continue
            gid = previous["id"] if previous else "scope-"+fingerprint([fid,ids,evidence])[:20]
            inferred = not previous or previous["members"] != ids or bool(reference)
            g = subject(gid,"shared",fid,evidence,value=match["amount"],hint=match[0],members=ids)
            g["marker"] = "各"
            if corrected:
                g.update(ocr_marker="名", value="".join(match["amount"].split()))
            if guard.conflict(g, facts):
                continue
            number += 1
            g["trace"] = dict(eligible=ids,boundary=boundary,fixed=bool(match["count"]),
                              number=number,inferred=inferred)
            if merged:
                g["trace"]["merged_windows"] = True
                duplicate, = old - {merged}
                del facts[duplicate]
                for t in tickets[:]:
                    if duplicate in t["keys"]:
                        t["keys"] = [k for k in t["keys"] if k!=duplicate]
                        if not t["keys"]:
                            tickets.remove(t)
            elif inferred and previous and not reference:
                g["trace"]["declared_count"] = len(previous["members"])
            if recovered:
                g["trace"]["recovered"] = True
                if reference:
                    g["trace"]["source_declaration"] = True
            risks = previous["risks"] if previous and not recovered else []
            g["risks"] = list(dict.fromkeys(risks + [
                "请核图确认「各」的适用范围和全部药味。",boundary]))
            if corrected:
                g["risks"].insert(0, MARKER_RISK)
            facts[gid] = g
            for oid in ids:
                k = oid+"/dose"
                placeholder = subject(k,"dose",fid,[],deps=[oid+"/owner"],oid=oid,
                                      blocked="请在共享工单核对成员，未纳入的药味剂量尚未查实。")
                placeholder.update(scope_id=gid,unresolved=True,context=facts[oid+"/owner"]["evidence"])
                facts[k] = placeholder
            if prior:
                index, pt = prior
                k = keys[index]["dose"]
                f = facts[k]
                if (k not in protected and f["kind"]=="dose" and not f["evidence"]
                        and rows[index]["candidate"].get("d") in _EMPTY):
                    ev = loc.locate(proof(layout,pt))
                    if all(p["bbox"] and p["image_version"] for p in ev):
                        value = layout.raw[slice(*pt)]
                        f.update(value=value,original=value,evidence=ev,adjacent=True,
                                 risks=["紧随药名的独立剂量候选，请核对原图及归属。"])
                        for ticket in tickets:
                            if (ticket["kind"]=="unassigned_amount" and ticket["formula_id"]==fid
                                    and ticket["evidence"]==ev):
                                ticket.update(keys=[k],kind="ingredient",label="独立剂量待核",reasons=f["risks"])
            for key in keys[:start]:
                f = facts[key["dose"]]
                if f["kind"]=="dose" and f["id"] not in protected:
                    _pending(f,facts[key["owner"]],"未纳入后列共享剂量，尚未查实。")
            literal = loc.locate(proof(layout, (spans[end][0], match.end()))) if reference else None
            _ticket(tickets,form,g,ids,with_last=literal,filled={r["occurrence_id"]+"/dose" for r in subset
                    if r["candidate"].get("d") in _EMPTY and
                    not any("ocr_not_observed" in reasons for field,reasons in r["field_reasons"].items()
                            if field!="dose")})
            bind_scope(g,ids,facts,form,tickets)
        for end,match in readings.items():
            _untraced_marker(layout,loc,match,rows[end],facts[keys[end]["dose"]],form,tickets)


# Read a declaration between its last member and the next name. Unlike a
# backward inference this pass can never add an owner or change the dose.
# Small parallel columns sometimes put the scope word *after* the amount.
_WRITTEN_COUNT = re.compile(rf"({_NUM}{{1,4}})\s*味")
_STOP = re.compile(r"。|；|;|右作|上作|每服|每用|服法|制法|用法")
_MARKERS = {"各","俱","均"}


def _restore_group(layout, loc, guard, starts, group, rows, facts):
    """Return a literal citation, a separate image-only option, or a reason."""
    issues = {why for row in rows for why in row["field_reasons"].get("members",())}
    if "declared_member_count" in issues:
        return "原文明示的味数与本组不符，请先核对成员。"
    if issues.intersection({"intervening_independent_dose","competing_dose_claim","simultaneous_individual_claim"}):
        return "本组包含独立剂量，请先核对成员和剂量。"
    if len(rows) < 2 or not _consistent_declaration(rows) or not all(map(_safe,rows)):
        return "请先核对缺失的药味、条件或重复归属。"
    syntax = guard.syntax
    marker = syntax.comparable(group["marker"]) if isinstance(group["marker"],str) else ""
    # A model may include the introductory words in its scope marker.
    intro = re.fullmatch(syntax.intro + r"(?P<word>[各俱均])?", marker) if marker else None
    if intro and not (syntax.modern and "巳" in marker and not intro["word"]):
        marker = intro["word"] or "各"
    value = group["value"]
    if marker not in _MARKERS or not isinstance(value,str) or not syntax.quantity.fullmatch(value.strip()):
        return "范围词或剂量不明确，请核对原文。"
    members = [facts[k+"/owner"]["evidence"] for k in group["members"]]
    if not all(members):
        return "有药名尚未定位。"
    reason = guard.member_conflict(members)
    if reason:
        return reason
    end = guard.bounds(members[-1])[1]
    bound = starts[bisect_right(starts,end-1)]
    raw = layout.raw
    stop = _STOP.search(raw,end,bound)
    right = min(bound, stop.start() if stop else bound, end+96)
    segment = raw[end:right]
    # Require an unambiguous location. Never borrow a marker from a different
    # dose, the next ingredient or the following recipe.
    if syntax.total.search(segment):
        return "原文含合计量，不能作为每味的共享剂量。"
    counts = _WRITTEN_COUNT.findall(segment)
    if any(_count(n)!=len(members) for n in counts):
        return "原文明示的味数与本组不符，请先核对成员。"
    quantities = list(syntax.quantity.finditer(segment))
    if len(quantities)>1:
        return "末味后有多处剂量，共同引文无法唯一确定。"
    if quantities and syntax.comparable(quantities[0][0])!=syntax.comparable(value):
        return "末味后的原文剂量与候选不符。"
    if _QUALIFIER.search(segment) or PASSAGE.search(segment) or END.search(segment):
        return "末味后有用法或条件边界。"
    match = syntax.declaration.search(raw,end,right)
    if not match:
        # A human may attest the displayed relation on the scan. This never
        # creates a quoted string, glyph verification or a publishable fact.
        group["image_only"] = True
        return ""
    amount = match["after"] or match["before"]
    if (marker != (match["pre"] or match["post"]) or syntax.comparable(value)!=syntax.comparable(amount)
            or syntax.tail.match(raw,match.end(),right)
            or any(ch in _MARKERS for ch in raw[end:match.start()]+raw[match.end():right])):
        return "共同引文中的范围词或剂量不唯一。"
    gap = raw[end:match.start()]
    if not _plain(gap):
        # Use a cited local preparation only if it covers the *entire* gap.
        prep = _row_span(layout,rows[-1],"processing")
        if (not prep or prep[0]<end or prep[1]>match.start() or _BROKEN.search(gap)
                or not _plain(raw[end:prep[0]]+raw[prep[1]:match.start()])):
            group["image_only"] = True
            return ""
    evidence = loc.locate(proof(layout,match.span()))
    if not evidence or not all(e["quote"].strip() and e["bbox"] and e["image_version"] for e in evidence):
        return "剂量原图无法定位。"
    proposed = dict(group,evidence=evidence,marker=marker,value=amount)
    reason = guard.conflict(proposed,facts)
    if reason:
        return reason
    note = ("原文中范围词「"+marker+"」在剂量之后。请对照原图核实这组药味。"
            if match["post"] else "已在末味后找到共同引文，请核对原图和成员。")
    group.update(evidence=evidence,marker=marker,value=amount,blocked="",risks=[note])
    return ""


def restore_declarations(item, view, loc, facts, forms, tickets, preserved):
    """Repair existing groups independently, even when another row has no span."""
    pending = [f for f in facts.values() if f["kind"]=="shared" and f["blocked"] and not f.get("ocr_marker")
               and f["id"] not in preserved and f["formula_id"] not in preserved]
    if not pending:
        return
    layout = Layout(item, compiler_version=view.get("compiler_version", "1.0"))
    guard = DoseGuard(item, view.get("compiler_version", "1.0"))
    starts = sorted(guard.bounds(f["evidence"])[0] for f in facts.values()
                    if f["kind"] in {"owner","title"} and f["evidence"]) + [len(layout.raw)]
    by_id = {r["occurrence_id"]:r for form in view["formulas"] for r in form["rows"]}
    by_form = {form["id"]:form for form in forms}
    for group in pending:
        rows = [by_id[k] for k in group["members"]]
        problem = _restore_group(layout,loc,guard,starts,group,rows,facts)
        if problem:
            group["blocked"] = problem
        elif not group.get("image_only"):
            _ticket(tickets,by_form[group["formula_id"]],group,group["members"])
            for t in tickets:
                if t["kind"]=="shared_dose" and group["id"] in t["keys"]:
                    t.update(evidence=group["evidence"],count=len(rows))


def hold_uncertain_scopes(item, view, facts):
    """A missing declaration must not be visually confirmed over an omitted owner.

    Work only with physical evidence. No proposed owner becomes a group member,
    and an earlier, complete declaration remains independent of a later gap.
    """
    if not view.get("owner_candidates"):
        return
    guard = DoseGuard(item, view["compiler_version"])
    pending = {}
    for candidate in view["owner_candidates"]:
        pending.setdefault(candidate["formula_id"], []).append(candidate)
    starts = sorted(guard.bounds(f["evidence"])[0] for f in facts.values()
                    if f["kind"] in {"owner","title"} and f["evidence"]) + [len(guard.raw)]
    for group in facts.values():
        if group["kind"]!="shared" or group["formula_id"] not in pending:
            continue
        members = [facts[key+"/owner"]["evidence"] for key in group["members"]]
        if not members or not all(members):
            continue
        lo = guard.bounds(members[0])[0]
        last = guard.bounds(members[-1])[1]
        hi = (max(last,guard.bounds(group["evidence"])[1]) if group["evidence"]
              else starts[bisect_right(starts,last-1)])
        missing = [p["id"] for p in pending[group["formula_id"]]
                   if lo < p["span"][1] and p["span"][0] < hi]
        if missing:
            group["pending_owner_ids"] = missing
            group.pop("image_only",None)
            group["blocked"] += "范围内还有跨窗待核药味，暂不自动分配剂量。"


def _ticket(tickets, form, group, ids, *, filled=frozenset(), with_last=None):
    gid = group["id"]
    replace = {oid+"/dose" for oid in ids} | {gid}
    found = False
    for ticket in tickets[:]:
        if ticket["formula_id"]!=form["id"]:
            continue
        if ticket["kind"]=="shared_dose" and gid in ticket["keys"]:
            found = True
            ticket.update(keys=[gid],high=True,reasons=group["risks"])
        elif (with_last and ticket["kind"]=="shared_dose" and ticket["keys"]==[ticket["id"]]
              and ticket.get("codes")==["group_source_review"]
              and ticket["evidence"] in (with_last,group["evidence"])):
            # A source-only orphan and the recovered group describe the same
            # anchored text. Never fold a structural warning or another occurrence.
            tickets.remove(ticket)
        elif ticket["kind"]=="ingredient" and replace.intersection(ticket["keys"]):
            if (filled.intersection(ticket["keys"]) and "ocr_not_observed" in ticket.get("codes",())
                    and set(ticket["codes"]) <= {"ocr_not_observed","source_review","title_source_review"}):
                ticket["codes"] = [c for c in ticket["codes"] if c!="ocr_not_observed"]
                if not ticket["codes"]:
                    tickets.remove(ticket)
                    continue
            ticket["keys"] = [k for k in ticket["keys"] if k not in replace]
            if not ticket["keys"]:
                tickets.remove(ticket)
        elif ticket["kind"]=="unassigned_amount" and ticket["evidence"]:
            # Coalesce only the exact same source occurrence, never equal text elsewhere.
            if all(any(a["leaf_ref"]==b["leaf_ref"] and b["leaf_start"]<=a["leaf_start"]
                       and a["leaf_end"]<=b["leaf_end"] for b in group["evidence"]) for a in ticket["evidence"]):
                tickets.remove(ticket)
    if not found:
        tickets.append(dict(id="ticket-"+gid,kind="shared_dose",label="共享剂量",formula_id=form["id"],
                            keys=[gid],reasons=group["risks"],count=len(ids),high=True,evidence=group["evidence"]))
