"""Read-only target coverage alarms for opt-in review of extraction windows.

A structured response can describe a visible neighboring card and omit its target.
One literal contact is only a necessary signal. No semantic rejection, retry or
inferred text is authorized by this module.
"""
from __future__ import annotations

from collections import Counter

from ..semantic_card.layout import GroundingError, Layout
from .anchors import intersects


def _objects(value):
    if isinstance(value, list):
        yield from (v for v in value if isinstance(v, dict))


def citations(doc):
    """Only extraction fields, never explanatory strings or unresolved notes."""
    for form in _objects(doc.get("formulas")):
        yield "title", form.get("t")
        for row in _objects(form.get("rows")):
            for key in ("h", "d", "p", "c"):
                yield key, row.get(key)
        for key in ("g", "a"):
            for node in _objects(form.get(key)):
                yield key, node.get("q")
    for node in _objects(doc.get("notes")):
        yield "notes", node.get("q")


def inspect_window(layout, window, response):
    lo, start, end, hi = window
    if not 0 <= lo <= start < end <= hi <= len(layout.blocks):
        raise ValueError("invalid target interval")
    target = layout.bounds((start, end))
    visible = layout.bounds((lo, hi))
    response = response if isinstance(response, dict) else {}
    obj = response.get("document")
    doc = obj if isinstance(obj, dict) else {}
    failed = (response.get("usable") is False or
              response.get("status", "ok") not in ("ok", "schema_error") or
              not isinstance(doc.get("formulas"), list))
    counts = Counter()
    contacts = set()
    if not failed:
        for kind, value in citations(doc):
            if not isinstance(value, str) or not value or value in {"?", "-", "!", "~"}:
                continue
            if kind == "d" and value.startswith("@"):
                continue
            try:
                hits = layout.matches(value, visible=visible)
            except GroundingError:
                counts["unlocated"] += 1
                continue
            if not hits:
                counts["unlocated"] += 1
                continue
            if len(hits) > 1:
                counts["ambiguous"] += 1
            inside = [p for p in hits if intersects(p, target)]
            if not inside:
                counts["context"] += 1
            elif len(inside) == len(hits):
                counts["target"] += 1
                counts["herbs"] += int(kind == "h")
                contacts.update(inside)
            else:
                counts["uncertain_region"] += 1

    if failed:
        state = "failed"
    elif counts["target"]:
        state = "target_contact"
    elif counts["uncertain_region"]:
        state = "ambiguous_region"
    elif counts["context"]:
        state = "context_only"
    elif counts["unlocated"]:
        state = "no_grounded_citation"
    else:
        state = "no_citation"
    reason = state
    if not failed and not doc['formulas']:
        if counts['target'] and doc.get('notes'):
            reason = 'non_formula_notes'
        elif not doc.get('notes') and not doc.get('unresolved') and response.get('status','ok')=='ok':
            reason = 'legal_empty'
        elif state == 'no_citation':
            reason = 'unresolved_only'
    elif state == 'context_only' and counts['unlocated']:
        reason = 'mixed_unlocated'
    review = state != 'target_contact' and reason != 'legal_empty'
    return dict(window=tuple(window), span=target, visible=visible, request_id=response.get("request_id"),
                state=state, counts=dict(counts), contacts=sorted(contacts),
                review=review, reason=reason,
                # A salvageable envelope can have an extra key or unresolved
                # context notes. Neither constitutes contact with a target.
                recoverable=(reason == 'context_only' and any(
                    f.get('t') or f.get('rows') for f in _objects(doc.get('formulas')))),
                priority="high" if state in ("failed", "context_only") else
                         "normal" if review else "none")


def inspect_targets(item, responses):
    """Report physical coverage of terminal (already adapted) windows in input order."""
    from .requests import check_windows
    layout = Layout(item)
    pairs = [(tuple(w) if w else (0, 0, len(layout.blocks), len(layout.blocks)), r)
             for w, r in responses]
    check_windows(layout, [w for w, _ in pairs])
    return [inspect_window(layout, w, r) for w, r in pairs]
