"""Exercise the real web application with one offline copy of a book.

Usage: python scripts/check_semantic_graph.py BOOK_ID [--output DIRECTORY] [--checks graph|review|snapshot]
Requires Node, Playwright (or playwright-core) and a Chromium executable.
The baseline fixture is 奇效良方_第7冊-1, with at least one confirmable shared
dose, a separately dosed ingredient and a retained review conflict.
Only the selected book's pages, blocks and active receipt are copied. Mutation
tests start with no prior decisions. The read-only snapshot check also copies
the sealed review history. All copies are deleted when the test exits.
"""
from __future__ import annotations

import argparse
from contextlib import closing
import os
from pathlib import Path
import shutil
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def copy_book(book_id, root, *, with_history=False):
    from app import store
    from app.config import PathConfig
    from app.semantic_db import database
    from app.semantic_source import snapshot

    src = PathConfig()
    dst = store.PATHS
    if dst.data_dir.resolve() != root.resolve() or dst.db_path.resolve().is_relative_to(src.data_dir.resolve()):
        raise RuntimeError("Independent data directory required")
    uri = src.db_path.resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as old, database(write=True) as new:
        old.row_factory = sqlite3.Row
        old.execute("PRAGMA query_only=1")
        old.execute("BEGIN")

        def transfer(table, where="book_id=?"):
            rows = old.execute(f"SELECT * FROM {table} WHERE {where}", (book_id,)).fetchall()
            for row in rows:
                values = dict(row)
                if table == "pages":
                    image = Path(row["image_path"]).resolve()
                    if image.parent != src.uploads_dir.resolve():
                        raise ValueError("This test needs managed upload images")
                    target = dst.uploads_dir / image.name
                    shutil.copyfile(image, target)
                    values["image_path"] = str(target)
                if table == "semantic_jobs" and not with_history:
                    values.update(test_only=1, revision=0)
                fields = ",".join(values)
                marks = ",".join("?" for _ in values)
                new.execute(f"INSERT INTO {table}({fields}) VALUES({marks})", list(values.values()))
            return rows

        if not transfer("books"):
            raise ValueError("Book does not exist")
        pages = transfer("pages", "book_id=? ORDER BY page_no")
        for table in ("blocks", "page_layouts", "block_revisions", "collation_columns"):
            transfer(table, "page_id IN (SELECT page_id FROM pages WHERE book_id=?)")
        transfer("semantic_epochs")
        jobs = transfer("semantic_jobs", "book_id=? AND active=1")
        if len(jobs) != 1 or jobs[0]["stamp"] != snapshot(new, book_id)["stamp"]:
            raise ValueError("Missing or out-of-date extraction. No new OCR or API call will be made.")
        if with_history:
            # Preserve the recorded reviewer type. Re-labelling prior human
            # decisions as test decisions would invalidate their evidence.
            os.environ["TCM_SEMANTIC_TEST"] = str(int(jobs[0]["test_only"]))
            events = transfer("semantic_events", "job_id IN (SELECT job_id FROM semantic_jobs WHERE book_id=? AND active=1)")
            if len(events) != jobs[0]["revision"]:
                raise ValueError("Incomplete review history")
        return pages[0]["page_id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("book_id")
    parser.add_argument("--checks", choices=("graph", "review", "snapshot"), default="graph")
    parser.add_argument("--output", type=Path, default=ROOT/"output"/"semantic_graph_checks")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="tcm-graph-check-") as d:
        os.environ.update(TCM_WORKBENCH_DATA=d, TCM_SEMANTIC_LIVE="0", TCM_SEMANTIC_TEST="1")
        for k in ("TCM_LLM_API_KEY", "TCM_SEMANTIC_KEY"):
            os.environ.pop(k, None)
        # Replaying the sealed compiler output needs the same local dictionaries.
        if (ROOT/"data"/"lexicon").is_dir():
            shutil.copytree(ROOT/"data"/"lexicon", Path(d)/"lexicon")
        snapshot_only = args.checks == "snapshot"
        first = copy_book(args.book_id, Path(d), with_history=snapshot_only)
        from app import main as workbench
        import uvicorn

        if snapshot_only:
            from fastapi import Response

            @workbench.app.middleware("http")
            async def read_only(request, call_next):
                if request.method not in {"GET", "HEAD"}:
                    return Response(status_code=405)
                return await call_next(request)

        args.output.mkdir(parents=True, exist_ok=True)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            server = uvicorn.Server(uvicorn.Config(workbench.app, host="127.0.0.1", port=port,
                                                   lifespan="off", log_level="warning", access_log=False))
            worker = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
            worker.start()
            try:
                limit = time.monotonic()+15
                while not server.started:
                    if not worker.is_alive() or time.monotonic() > limit:
                        raise RuntimeError("Failed to start isolated workbench")
                    time.sleep(.05)
                script = "check_semantic_graph.cjs" if args.checks == "graph" else "check_review_navigation.cjs"
                subprocess.run(["node", str(Path(__file__).with_name(script)),
                                f"http://127.0.0.1:{port}", args.book_id, first, str(args.output.resolve()), args.checks],
                               check=True, cwd=ROOT, timeout=300)
            finally:
                server.should_exit = True
                worker.join(15)


if __name__ == "__main__":
    main()
