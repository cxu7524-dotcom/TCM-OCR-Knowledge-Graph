"""Run with Python in the project venv and Node Playwright + Chromium installed.

This standalone check starts its own temporary application, database, and scan.
Use CHROMIUM_PATH to select an existing Chromium executable. With --editor-only
this test opens the collation page directly and stops after the text checks.
"""
import socket
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def app_with_sample(root):
    # Configure paths before importing modules that cache them or mount uploads.
    from app import config

    paths = replace(config.CONFIG.paths, data_dir=root, uploads_dir=root / "uploads",
                    store_dir=root / "store", db_path=root / "store" / "test.sqlite3",
                    reports_dir=root / "reports", imports_dir=root / "imports",
                    demo_dir=root / "demo", annotation_dir=root / "annotation",
                    samples_dir=root / "samples")
    config.CONFIG = replace(config.CONFIG, paths=paths)
    from app import main, store
    from app.schemas import OCRResult
    from tests.test_column_alignment import fixture

    if store.PATHS != paths or main.CONFIG.paths != paths:
        raise RuntimeError("The test requires an isolated application and store")
    main.kick_rebuild = lambda **kwargs: None
    page, image = fixture()
    scan = paths.uploads_dir / "test.png"
    scan.write_bytes(image)
    page["image_path"] = str(scan)
    page["layout"]["page_id"] = page["page_id"]
    store.save_ocr_page(OCRResult.from_dict(page))

    # Duplicate one measured column to produce four uncertain positions, plus two margins.
    row = page["blocks"][0]
    region = page["layout"]["detail"]["raw_regions"][0]
    page["page_id"] = page["layout"]["page_id"] = row["page_id"] = "uncertain"
    row["block_ref"] = region["block_ref"] = "uncertain:b"
    boxes = region["column_boxes_deskew"]
    boxes.insert(1, boxes[1])
    for side, label, x in [("right", "經", 170), ("left", "卷", 0)]:
        page["layout"]["detail"]["raw_regions"].append(dict(
            region_id="margin-" + side, side=side, region_type="top_margin",
            parsed_text=label, source_bbox=[x, 0, x + 80, 20], evidence_state="pending"))
    store.save_ocr_page(OCRResult.from_dict(page))
    return main.app


def run():
    with tempfile.TemporaryDirectory() as root, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server = uvicorn.Server(uvicorn.Config(app_with_sample(Path(root)), log_level="warning"))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started:
                if not thread.is_alive() or time.monotonic() >= deadline:
                    raise RuntimeError("Temporary server did not start")
                time.sleep(.01)
            subprocess.run(["node", str(Path(__file__).with_suffix(".cjs")), origin, *sys.argv[1:]],
                           check=True)
        finally:
            server.should_exit = True
            thread.join(timeout=10)


if __name__ == "__main__":
    run()
