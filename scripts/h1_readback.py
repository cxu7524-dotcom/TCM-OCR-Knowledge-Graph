"""独立计时 GET /ocr 的后端处理。绝不把读快照耗时算作当次识别。"""
from dataclasses import replace
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from h1_compare import OUT, rows, save

sys.path.insert(0, str(OUT.parents[1]))
from app.config import CONFIG


def run(folder, runs):
    paths = replace(CONFIG.paths, data_dir=folder, store_dir=folder/"store", uploads_dir=folder/"uploads",
                    imports_dir=folder/"imports", db_path=folder/"store/replay.sqlite3", reports_dir=folder/"reports")
    object.__setattr__(CONFIG, "paths", paths)
    from app import main, store
    from app.schemas import OCRResult
    assert store.PATHS.db_path == paths.db_path
    store.init_db()
    results = []
    for name in runs:
        for rec in rows(name):
            ocr = OCRResult.from_dict(rec["page"])
            original = Path(rec["path"])
            dst = paths.uploads_dir / original.name
            dst.write_bytes(original.read_bytes())
            ocr.image_path = str(dst)
            store.save_ocr_page(ocr)
            start = perf_counter()
            result = main.get_ocr(ocr.page_id)
            data = json.dumps(result, ensure_ascii=False).encode("utf8")
            duration = perf_counter()-start
            assert result["image_url"] and result["page"]["engine"] == "h1_v2"
            alignment = result["column_alignment"] or {}
            assert not any(it["source"] == "raw_regions" and
                           ocr.layout.detail["raw_regions"][it["index"]]["region_type"] == "top_margin"
                           for it in result["ocr_review_items"])
            results.append(dict(run=name, i=rec["i"], seconds=duration, bytes=len(data),
                                columns=len(alignment.get("columns", [])), review=alignment.get("review_count"),
                                reason=alignment.get("reason"), accepted=len(result["blocks"])))
    save("readback.csv", results)
    print(len(results), "次 /ocr 后端读取，平均秒",sum(r["seconds"] for r in results)/len(results))


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=OUT) as temp:
        run(Path(temp),sys.argv[1:])
