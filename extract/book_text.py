"""整书按正文顺序抽取。页界只定位来源，缺页和卷界中断归属。"""
from __future__ import annotations

from dataclasses import replace
import re

from app.schemas import OCRResult, source_hash_of
from extract.formula_segments import _Stream, _starts
from ocr.normalize import normalize_text

VOLUME = re.compile(r'^\s*卷(?:之)?[〇零一二三四五六七八九十百千\d]+')
VERSION = 'book-text-1'


def body(item):
    return sorted((b for b in item["blocks"] if b.text.strip() and b.kind != "small_column_evidence"),
                  key=lambda b: (b.reading_order, b.line_id, b.block_ref))


def text_pages(items):
    for item in items:
        page = item["page"]
        yield dict(page_id=page["page_id"], page_no=page["page_no"], content_version=page["content_version"],
                   lines=[dict(line_id=b.line_id, block_ref=b.block_ref, text=b.text) for b in body(item)])


def _runs(items):
    previous, run = None, []
    for item in items:
        page = item["page"]
        blocks = body(item)
        if previous and (page["page_no"] != previous["page_no"] + 1 or
                         page.get("is_demo") != previous.get("is_demo") or
                         page.get("volume") != previous.get("volume") or not blocks):
            if run:
                yield run
            run = []
        for b in blocks:
            if run and VOLUME.match(b.text):
                yield run
                run = []
            run.append((page, b))
        previous = page
    if run:
        yield run


def _sections(blocks):
    # 长卷先在整个连续字符流上找方题，按完整条目分批，避免在页尾或任意字数截方。
    if sum(len(b.text) for b in blocks) < 8000:
        yield blocks
        return
    stream = _Stream(blocks)
    starts = {s["start"] for s in _starts(stream) if s["name_norm"]}
    left = offset = 0
    for part in stream.parts:
        if part["start"] in starts and part["start"] - offset >= 5000:
            end = part["block"].reading_order
            yield blocks[left:end]
            left, offset = end, part["start"]
    if left < len(blocks):
        yield blocks[left:]


def extract_book_text(items, derive):
    """读取一次已保存的正文快照，返回一份全书结果。无页级生成、图像重识别或模型调用。"""
    output = dict(version=VERSION, formulas=[], entities=[], triples=[], unresolved=[], ocr_suspects=[])
    for run in _runs(items):
        pages = {p["page_id"]: p for p, _ in run}
        book_id = run[0][0]["book_id"]
        virtual = "book-" + source_hash_of(book_id)
        refs, lines, blocks = {}, {}, []
        for index, (page, b) in enumerate(run):
            line = "line-" + source_hash_of(page["page_id"], b.block_ref, b.line_id)
            ref = virtual + ":" + line
            refs[ref] = lines[line] = b
            blocks.append(replace(b, page_id=virtual, line_id=line, block_ref=ref, reading_order=index,
                                  text_norm=normalize_text(b.text)))
        def restore(obj):
            if isinstance(obj, list):
                return [restore(v) for v in obj]
            if not isinstance(obj, dict):
                return obj
            result = {k: restore(v) for k, v in obj.items()}
            block = refs.get(obj.get("block_ref")) or lines.get(obj.get("line_id"))
            if block:
                result.update(page_id=block.page_id, page_no=pages[block.page_id]["page_no"],
                              line_id=block.line_id, block_ref=block.block_ref)
                if "reading_order" in obj:
                    result["reading_order"] = block.reading_order
            if "evidence_refs" in obj:
                result["evidence_refs"] = [refs[r].block_ref if r in refs else r for r in obj["evidence_refs"]]
            return result
        for section in _sections(blocks):
            ocr = OCRResult(page_id=virtual, blocks=section, is_demo=run[0][0].get("is_demo", False))
            current = derive(ocr, "rules", book_text=True)
            for formula in current["formula_extraction"]["formulas"]:
                f = restore(formula)
                anchor = f["start_cue"]["sources"][0]
                f.update(page_id=anchor["page_id"], page_no=anchor["page_no"])
                for row in f["rows"]:
                    source = row["herb"]["source"]["sources"][0]
                    row["source_page_id"] = source["page_id"]
                    row["source_page_no"] = source["page_no"]
                output["formulas"].append(f)
            for key in ("entities", "triples"):
                for obj in current[key]:
                    value = restore(obj.to_dict())
                    if value["page_id"] not in pages:
                        raise ValueError("整书抽取缺少原文定位")
                    output[key].append(value)
            output["unresolved"].extend(restore(current["unresolved"]))
            output["ocr_suspects"].extend(restore(current["extraction"].get("ocr_suspects", [])))
    return output
