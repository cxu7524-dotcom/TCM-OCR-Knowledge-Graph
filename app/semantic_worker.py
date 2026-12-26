"""Task-local process. Never change the main server's QA or extraction environment.

Only the existing journaled transport may send Layout.wire(). Progress is one
small JSON line per attempt. Successful/failed terminal replies stay server-side.
"""
from __future__ import annotations

from dataclasses import asdict
import sys

from extract.deepseek_primary.protocol import RequestSettings, prompt_text
from extract.deepseek_primary.requests import collect
from extract.deepseek_primary.usage import PrimaryClient
from extract.semantic_card.autodl import BASE
from extract.semantic_card.budget import FLASH, BudgetStop
from extract.semantic_card.execution import RecoveryPlan
from extract.semantic_card.layout import Layout
from extract.semantic_card.protocol import Cards, INPUT_VERSION, SCHEMA_VERSION, compact, fingerprint, parse

PLAN = RecoveryPlan(mode="W0")
LIMIT = 64
COMPILER_VERSION = '2.0'


def settings_for(prompt):
    if prompt not in ("p1", "p2_primary"):
        raise ValueError("unsupported prompt")
    return RequestSettings(model=FLASH, prompt=prompt)


def configuration(prompt):
    s = settings_for(prompt)
    return fingerprint([BASE, asdict(s), prompt_text(prompt), asdict(PLAN), "A6", COMPILER_VERSION,
                        INPUT_VERSION, SCHEMA_VERSION, Cards.model_json_schema()])


def collect_book(item, prompt, client, notify):
    layout = Layout(item)
    def observe(event):
        record = {k: event.get(k) for k in
                  ("window", "root", "status", "cache_hit", "request_id", "retry", "depth", "elapsed")}
        # The journal marks all non-sends as cache_hit, including a miss.
        record["cache_hit"] = bool(record["cache_hit"] and record["request_id"]
                                   and record["status"] not in {"missing_or_corrupt_receipt",
                                                               "ledger_mismatch", "in_flight"})
        notify(record)
    # Same collect + replay as deepseek_primary.execute, with the progress hook.
    run = collect(client, layout, settings=settings_for(prompt), experiment="workbench56",
                  plan=PLAN, observe=observe)
    run.check(layout)
    return run.leaves


def main():
    def emit(kind, value):
        sys.stdout.buffer.write((compact([kind, value])+"\n").encode("utf-8"))
        sys.stdout.buffer.flush()
    try:
        data = parse(sys.stdin.buffer.read())
        limit = data.get("limit", LIMIT)
        if not 1 <= limit <= LIMIT:
            raise ValueError("invalid request limit")
        client = PrimaryClient(data["cache"], request_limit=limit, offline=not data["live"])
        if data["configuration"] != configuration(data["prompt"]):
            raise ValueError("configuration changed")
        leaves = collect_book(data["item"], data["prompt"], client, lambda value: emit("progress", value))
        emit("complete", leaves)
    except BudgetStop as exc:
        emit("failure", str(exc))
    except Exception as exc:
        emit("failure", type(exc).__name__)


if __name__ == "__main__":
    main()
