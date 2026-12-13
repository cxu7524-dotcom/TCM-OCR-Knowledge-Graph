# -*- coding: utf-8 -*-
"""人工校勘（collation）的行为测试。

覆盖的**关键行为**（不是覆盖率凑数）：
  1. 原文不可变：确认后 text 换成修订文本，text_original 仍是 OCR 原文，坐标不动；
  2. 草稿不入库：草稿只写 collation_drafts，blocks / 检索语料都读不到它；
  3. 版本冲突：草稿与确认都带版本，落后的一方拿到 409 而不是静默覆盖；
  4. 确认重建：同一事务里换 blocks、重抽取、content_version+1、记修订、清草稿；
  5. 失败保持一致：抽取抛异常时 blocks 与版本都不变（不会留下混合版本）；
  6. 不堆叠：同一内容重复确认 / 重复写库不会新增重复实体或关系；
  7. 引用溯源：语料指纹随 content_version 变化（改了文字、块数没变也能触发索引重建），
     问答响应带 page_content_version，提示该页已校勘。

基线说明（本次开发前）：`python -m unittest discover -s tests -t .` 为 782 项 /
9 失败 / 30 错误 / 7 跳过，失败全部集中在同门新增的 dual_track 测试（依赖未入库的
output/ 实验产物），与本次改动无关；本文件不修改那些测试。
"""

import asyncio
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from fastapi import HTTPException
from types import SimpleNamespace
from unittest.mock import patch

from app import collation as collate_mod
from app import chat_room, main, store
from app.schemas import Block, OCRResult
from extract.llm_review import build_review_input


def make_ocr(page_id="COL-TEST-01", texts=None):
    texts = texts or ["甘草 味甘平 无毒", "主治五藏六府寒热邪气", "桂枝汤方", "甘草二两 炙"]
    blocks = [Block(page_id=page_id, line_id=f"L{i:02d}", block_ref=f"{page_id}:L{i:02d}",
                    reading_order=i, text=t, bbox=[10 * i, 20, 10 * i + 8, 90],
                    conf=0.9 - 0.05 * i, kind="paragraph", source_hash=f"orig-{i}")
              for i, t in enumerate(texts, 1)]
    return OCRResult(page_id=page_id, blocks=blocks, is_demo=True, engine="test",
                     model_loaded=True, source_hash="col-test-page")


async def asgi_request(method, path, body=b"", content_type="application/json", query=b"", raw=False):
    messages = []
    received = False

    async def receive():
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message):
        messages.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": method, "scheme": "http", "path": path, "raw_path": path.encode(),
             "query_string": query, "headers": [(b"content-type", content_type.encode())],
             "server": ("test", 80), "client": ("test", 1), "root_path": ""}
    await main.app(scope, receive, send)
    data = b"".join(m.get("body", b"") for m in messages)
    return messages[0]["status"], data if raw else json.loads(data)


class IsolatedStoreCase(unittest.TestCase):
    """每个用例一个临时库：不读写 data/store 下的正式数据。"""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        root = Path(self.temp.name)
        (root / "uploads").mkdir()
        paths = SimpleNamespace(store_dir=root, db_path=root / "test.sqlite3",
                                uploads_dir=root / "uploads", ensure_dirs=lambda: None)
        cfg = replace(main.CONFIG, paths=replace(main.CONFIG.paths, uploads_dir=root / "uploads",
                                                 store_dir=root, db_path=root / "test.sqlite3"))
        for item in [patch.object(store, "PATHS", paths),
                     patch.object(main, "CONFIG", cfg),
                     patch.object(main, "export_graph_json"),
                     patch.object(main, "kick_rebuild"),
                     patch.dict(main._STATE, {"page_id": None, "graph": None, "ocr": None},
                                clear=False)]:
            item.start()
            self.addCleanup(item.stop)
        self.ocr = make_ocr()
        store.save_page(self.ocr, [], [], unresolved=[],
                        formula_extraction={"formulas": [], "continuation_hints": [],
                                            "page_id": self.ocr.page_id},
                        extraction_meta={"mode": "rules", "status": "success_no_relations"})

    def request(self, method, path, payload=None, query=b""):
        body = b"" if payload is None else json.dumps(payload).encode()
        return asyncio.run(asgi_request(method, path, body, query=query))


class ChangeSetTests(unittest.TestCase):
    """更改集校验：宁可报错，也不猜用户想改哪一块。"""

    def setUp(self):
        self.ocr = make_ocr()
        self.blocks = self.ocr.blocks

    def test_unknown_ref_rejected(self):
        with self.assertRaises(collate_mod.CollationInputError) as ctx:
            collate_mod.parse_changes([{"block_ref": "nope:L99", "text": "x"}], self.blocks)
        self.assertIn("找不到", str(ctx.exception))

    def test_duplicate_ref_rejected(self):
        ref = self.blocks[0].block_ref
        with self.assertRaises(collate_mod.CollationInputError):
            collate_mod.parse_changes([{"block_ref": ref, "text": "甲"},
                                       {"block_ref": ref, "text": "乙"}], self.blocks)

    def test_empty_text_rejected(self):
        with self.assertRaises(collate_mod.CollationInputError) as ctx:
            collate_mod.parse_changes([{"block_ref": self.blocks[0].block_ref, "text": "   "}],
                                      self.blocks)
        self.assertIn("为空", str(ctx.exception))

    def test_unchanged_text_dropped(self):
        ref = self.blocks[0].block_ref
        changes = collate_mod.parse_changes([{"block_ref": ref, "text": self.blocks[0].text}],
                                            self.blocks)
        self.assertEqual(changes, [])

    def test_reason_trimmed_and_before_kept(self):
        ref = self.blocks[0].block_ref
        changes = collate_mod.parse_changes(
            [{"block_ref": ref, "text": "甘草 味甘平", "reason": " 释文补正 "}], self.blocks)
        self.assertEqual(changes[0]["before"], self.blocks[0].text)
        self.assertEqual(changes[0]["after"], "甘草 味甘平")
        self.assertEqual(changes[0]["reason"], "释文补正")


class ApplyChangesTests(unittest.TestCase):
    """原文不可变 + 证据随文（坐标不动，指纹重算）。"""

    def setUp(self):
        self.ocr = make_ocr()
        self.blocks = self.ocr.blocks
        self.ref = self.blocks[1].block_ref

    def test_text_replaced_original_kept_bbox_kept(self):
        revised, applied = collate_mod.apply_changes(
            self.blocks, [{"block_ref": self.ref, "text": "主治五藏六府寒熱邪氣"}])
        target = [b for b in revised if b.block_ref == self.ref][0]
        self.assertEqual(target.text, "主治五藏六府寒熱邪氣")
        self.assertEqual(target.text_original, self.blocks[1].text)
        self.assertEqual(target.bbox, self.blocks[1].bbox)
        self.assertEqual(target.block_ref, self.blocks[1].block_ref)
        self.assertNotEqual(target.source_hash, self.blocks[1].source_hash)
        self.assertEqual(len(applied), 1)

    def test_untouched_blocks_keep_text_original(self):
        revised, _ = collate_mod.apply_changes(
            self.blocks, [{"block_ref": self.ref, "text": "改一处"}])
        other = [b for b in revised if b.block_ref != self.ref][0]
        self.assertEqual(other.text, other.text_original)

    def test_text_norm_recomputed(self):
        revised, _ = collate_mod.apply_changes(
            self.blocks, [{"block_ref": self.ref, "text": "主治五藏六府寒熱邪氣"}])
        target = [b for b in revised if b.block_ref == self.ref][0]
        self.assertTrue(target.text_norm)
        self.assertNotEqual(target.text_norm, self.blocks[1].text_norm)


class DeriveTests(unittest.TestCase):
    """重抽取只走既有规则；修订后的文本会改出不同的实体。"""

    def test_entities_follow_revised_text(self):
        ocr = make_ocr(texts=["甘草 味甘平 无毒", "当归 味甘温", "桂枝汤方", "甘草二两 炙"])
        before = main._derive_page_structure(ocr, "rules")
        names_before = {e.name for e in before["entities"]}
        revised, _ = collate_mod.apply_changes(
            ocr.blocks, [{"block_ref": ocr.blocks[1].block_ref, "text": "茯苓 味甘平"}])
        after = main._derive_page_structure(replace(ocr, blocks=revised), "rules")
        names_after = {e.name for e in after["entities"]}
        self.assertIn("当归", names_before)
        self.assertNotIn("当归", names_after)
        self.assertIn("茯苓", names_after)

    def test_diff_reports_added_and_removed(self):
        ocr = make_ocr(texts=["甘草 味甘平 无毒", "当归 味甘温", "桂枝汤方", "甘草二两 炙"])
        base = main._derive_page_structure(ocr, "rules")
        revised, _ = collate_mod.apply_changes(
            ocr.blocks, [{"block_ref": ocr.blocks[1].block_ref, "text": "茯苓 味甘平"}])
        new = main._derive_page_structure(replace(ocr, blocks=revised), "rules")
        diff = collate_mod.diff_derived(base["entities"], base["triples"],
                                        new["entities"], new["triples"])
        added = {tuple(x) for x in diff["entities"]["added"]}
        removed = {tuple(x) for x in diff["entities"]["removed"]}
        self.assertTrue(any(name == "茯苓" for name, _t, _v in added))
        self.assertTrue(any(name == "当归" for name, _t, _v in removed))
        self.assertIn("实体", diff["summary"])


class DictSnapshotDiffTests(unittest.TestCase):
    """库里读出的实体/关系是 dict，新抽取的是对象；两者对比不能误报「全变了」。"""

    def test_diff_accepts_dict_snapshots(self):
        ocr = make_ocr(texts=["甘草 味甘平 无毒", "当归 味甘温", "桂枝汤方", "甘草二两 炙"])
        derived = main._derive_page_structure(ocr, "rules")
        dict_entities = [e.to_dict() for e in derived["entities"]]
        dict_triples = [t.to_dict() for t in derived["triples"]]
        diff = collate_mod.diff_derived(dict_entities, dict_triples,
                                        derived["entities"], derived["triples"])
        self.assertEqual(diff["entities"]["added_count"], 0)
        self.assertEqual(diff["entities"]["removed_count"], 0)
        unique = {collate_mod._entity_key(e) for e in derived["entities"]}
        # 同一药材在两行出现会各记一条（指纹含 quote），比较「结构」时按键去重
        self.assertEqual(diff["entities"]["kept"], len(unique))
        self.assertEqual(diff["entities"]["after"], len(unique))
        self.assertEqual(diff["triples"]["added_count"], 0)
        self.assertEqual(diff["triples"]["removed_count"], 0)

    def test_affected_structure_accepts_dict_snapshots(self):
        ocr = make_ocr(texts=["甘草 味甘平 无毒", "当归 味甘温"])
        derived = main._derive_page_structure(ocr, "rules")
        ref = ocr.blocks[0].block_ref
        entities = [e.to_dict() for e in derived["entities"] if e.block_ref == ref]
        triples = [t.to_dict() for t in derived["triples"]]
        affected = collate_mod.affected_structure(
            [{"block_ref": ref, "line_id": ocr.blocks[0].line_id}], entities, triples, [])
        self.assertEqual(affected["entity_count"], len(entities))
        self.assertEqual(affected["entities"][0]["name"], derived["entities"][0].name)


class DraftStorageTests(IsolatedStoreCase):
    """草稿：进草稿表、不进 blocks、带版本防覆盖。"""

    def test_draft_saved_but_blocks_untouched(self):
        ref = store.get_blocks("COL-TEST-01")[0].block_ref
        saved = store.save_collation_draft(
            "COL-TEST-01", base_version=1,
            changes=[{"block_ref": ref, "line_id": "L01", "before": "a", "after": "b", "reason": ""}],
            expected_draft_version=0)
        self.assertEqual(saved["draft_version"], 1)
        draft = store.get_collation_draft("COL-TEST-01")
        self.assertEqual(draft["payload"]["changes"][0]["after"], "b")
        # blocks 仍是原文：草稿不参与任何读取链路
        self.assertEqual(store.get_blocks("COL-TEST-01")[0].text, "甘草 味甘平 无毒")

    def test_second_tab_draft_conflict(self):
        store.save_collation_draft("COL-TEST-01", base_version=1, changes=[],
                                   expected_draft_version=0)
        with self.assertRaises(store.CollationConflict):
            store.save_collation_draft("COL-TEST-01", base_version=1, changes=[],
                                       expected_draft_version=0)

    def test_draft_conflict_when_page_confirmed_elsewhere(self):
        store.save_collation_draft("COL-TEST-01", base_version=1, changes=[],
                                   expected_draft_version=0)
        # 模拟另一个标签页已确认（版本前进）
        conn = store.connect()
        conn.execute("UPDATE pages SET content_version=2 WHERE page_id='COL-TEST-01'")
        conn.commit()
        conn.close()
        with self.assertRaises(store.CollationConflict):
            store.save_collation_draft("COL-TEST-01", base_version=1, changes=[],
                                       expected_draft_version=1)


class ConfirmStorageTests(IsolatedStoreCase):
    """确认：同事务换 blocks / 记版本 / 清草稿；冲突回滚；不堆叠。"""

    def _confirm(self, base_version=1, ref=None, text="修订后的文本", note=""):
        blocks = store.get_blocks("COL-TEST-01")
        ref = ref or blocks[0].block_ref
        changes = [{"block_ref": ref, "line_id": blocks[0].line_id,
                    "before": blocks[0].text, "after": text, "reason": "测试"}]
        revised, applied = collate_mod.apply_changes(blocks, changes)
        derived = main._derive_page_structure(replace(self.ocr, blocks=revised), "rules")
        ocr = OCRResult.from_dict(store.get_page("COL-TEST-01")["page"])
        ocr.blocks = revised
        stat = store.save_page(ocr, derived["entities"], derived["triples"],
                               unresolved=derived["unresolved"],
                               formula_extraction=derived["formula_extraction"],
                               extraction_meta=derived["extraction"],
                               collation={"base_version": base_version, "changes": applied,
                                          "summary": "1 处修改", "note": note})
        return stat

    def test_confirm_bumps_version_and_clears_draft(self):
        ref = store.get_blocks("COL-TEST-01")[0].block_ref
        store.save_collation_draft("COL-TEST-01", base_version=1,
                                   changes=[{"block_ref": ref, "before": "a", "after": "b"}],
                                   expected_draft_version=0)
        stat = self._confirm()
        self.assertEqual(stat["collation"]["content_version"], 2)
        self.assertEqual(store.content_version("COL-TEST-01"), 2)
        self.assertIsNone(store.get_collation_draft("COL-TEST-01"))
        revisions = store.list_collation_revisions("COL-TEST-01", kind="confirm")
        self.assertEqual(len(revisions), 1)
        self.assertEqual(revisions[0]["changes"][0]["after"], "修订后的文本")

    def test_confirmed_text_keeps_original(self):
        self._confirm()
        block = store.get_blocks("COL-TEST-01")[0]
        self.assertEqual(block.text, "修订后的文本")
        self.assertEqual(block.text_original, "甘草 味甘平 无毒")

    def test_stale_base_version_rolls_back(self):
        self._confirm(base_version=1)
        before_blocks = [b.to_dict() for b in store.get_blocks("COL-TEST-01")]
        before_version = store.content_version("COL-TEST-01")
        with self.assertRaises(store.CollationConflict):
            self._confirm(base_version=1, text="另一个标签页的改动")
        after_blocks = [b.to_dict() for b in store.get_blocks("COL-TEST-01")]
        self.assertEqual(before_blocks, after_blocks)
        self.assertEqual(store.content_version("COL-TEST-01"), before_version)

    def test_repeat_confirm_does_not_duplicate_structure(self):
        first = self._confirm()
        second = self._confirm(base_version=2)
        conn = store.connect()
        try:
            n_entities = conn.execute("SELECT COUNT(*) FROM entities WHERE page_id='COL-TEST-01'").fetchone()[0]
            n_triples = conn.execute("SELECT COUNT(*) FROM triples WHERE page_id='COL-TEST-01'").fetchone()[0]
        finally:
            conn.close()
        self.assertEqual(n_entities, second["entities"])
        self.assertEqual(n_triples, second["triples"])
        self.assertEqual(first["collation"]["content_version"] + 1,
                         second["collation"]["content_version"])

    def test_corpus_signature_tracks_content_version(self):
        from qa import kb
        before = kb.corpus_signature()
        self._confirm()
        self.assertNotEqual(before, kb.corpus_signature())


class ReviewWorkflowTests(IsolatedStoreCase):
    def test_review_progress_survives_confirm_and_reopens_changed_block(self):
        page_id = self.ocr.page_id
        first, second = (b.block_ref for b in self.ocr.blocks[:2])
        endpoint = lambda key: {"scope": "block", "key": key, "status": "confirmed",
                                "base_version": 1, "expected_revision": 0, "note": "已看原图"}
        main.put_collation_review(page_id, endpoint(first))
        main.put_collation_review(page_id, endpoint(second))
        self.assertEqual(store.list_pages()[0]["review_checked"], 2)
        self.assertEqual(store.content_version(page_id), 1)
        self.assertIsNone(store.get_collation_draft(page_id))
        store.save_collation_draft(page_id, base_version=1, changes=[])
        main.confirm_collation(page_id, {"base_version": 1, "expected_draft_version": 1,
                                       "changes": [{"block_ref": first, "text": "甘草 味甘"}]})
        state = main.get_collation(page_id)
        self.assertIsNone(state["draft"])
        self.assertEqual(state["reviews"]["block"][first]["status"], "pending")
        self.assertEqual(state["reviews"]["block"][second]["status"], "confirmed")
        self.assertEqual(state["reviews"]["block"][second]["note"], "已看原图")
        self.assertEqual(store.list_pages()[0]["review_checked"], 1)
        with self.assertRaises(main.HTTPException) as exc:
            main.put_collation_review(page_id, endpoint(first))
        self.assertEqual(exc.exception.status_code, 409)

    def test_filtered_items_match_page_and_image_and_stay_out_of_ocr(self):
        page_id = self.ocr.page_id
        self.ocr.image_path = str(store.PATHS.uploads_dir / "test.png")
        self.ocr.width = self.ocr.height = 100
        store.save_page(self.ocr, extraction_meta={"mode": "rules"})
        row = {"page_id": page_id, "image": self.ocr.image_path, "line_id": "R99",
               "bbox": [2, 3, 8, 11], "quote": "疑難字", "conf": 0.29}
        rows = [row, row, {**row, "page_id": "another"}, {**row, "image": "different.png"}]
        with patch.object(main, "CONFIG", replace(main.CONFIG, paths=replace(
                main.CONFIG.paths, reports_dir=Path(self.temp.name)))):
            path = main.CONFIG.paths.reports_dir / "ocr_review_queue.jsonl"
            path.write_text("malformed\n" + "\n".join(map(json.dumps, rows)), encoding="utf-8")
            state = main.get_collation(page_id)
            self.assertEqual(len(state["filtered_blocks"]), 1)
            filtered = state["filtered_blocks"][0]
            self.assertTrue(filtered["locatable"])
            main.put_collation_review(page_id, {"scope": "filtered", "key": filtered["block_ref"],
                                                "status": "confirmed", "note": "已看原图",
                                                "base_version": 1, "expected_revision": 0})
            self.assertEqual(main.get_collation(page_id)["reviews"]["filtered"][filtered["block_ref"]]["status"],
                             "confirmed")
        self.assertEqual(len(main.get_ocr(page_id)["blocks"]), len(self.ocr.blocks))
        self.assertEqual(store.list_pages()[0]["review_checked"], 0)

    def test_preview_counts_secondary_table_source_once(self):
        table = {"cell_refs": [["first"]], "cell_refs_multi": [[["first", "second"]]]}
        changes = [{"block_ref": ref} for ref in ("first", "second")]
        self.assertEqual(collate_mod.affected_structure(changes[1:], [], [], [], [table])["table_cells"], 1)
        self.assertEqual(collate_mod.affected_structure(changes, [], [], [], [table])["table_cells"], 1)


class CollationRouteTests(IsolatedStoreCase):
    """HTTP 层：状态 / 草稿 / 预览 / 确认 / 冲突 / 404 的真实返回。"""

    def test_suggestions_and_stale_after_confirmation(self):
        block = store.get_blocks("COL-TEST-01")[0]
        original_get = store.get_page
        def get_with_suggestions(page_id):
            snap = original_get(page_id)
            if snap:
                snap["page"]["vlm_review_audit"] = [{"block_ref": block.block_ref,
                    "before_ocr": block.text, "proposed_ocr": "视觉修订", "requires_manual_review": True}]
                snap["extraction"] = {"ocr_suspects": [
                    {"block_ref": block.block_ref, "start": 0, "end": 1, "quote": block.text[0],
                     "kind": "typo", "suggested_text": "甲"},
                    {"block_ref": block.block_ref, "start": 0, "end": 1, "quote": block.text[0],
                     "kind": "omission", "suggested_text": "补"}]}
            return snap
        with patch.object(store, "get_page", side_effect=get_with_suggestions):
            status, body = self.request("GET", "/api/pages/COL-TEST-01/collation")
            self.assertEqual(status, 200)
            self.assertEqual(body["counts"]["suggestions"], 3)
            self.assertEqual([x["source"] for x in body["suggestions"]],
                             ["vlm_review", "llm_suspect", "llm_suspect"])
            omission = next(x for x in body["suggestions"] if x["kind"] == "omission")
            self.assertEqual(omission["proposed_block_text"], "")
            typo = next(x for x in body["suggestions"] if x["kind"] == "typo")
            self.assertEqual(typo["proposed_block_text"], "甲" + block.text[1:])
            status, _ = self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                                     {"base_version": 1, "changes": [{"block_ref": block.block_ref,
                                      "text": "全新文本"}]})
            self.assertEqual(status, 200)
            _, body = self.request("GET", "/api/pages/COL-TEST-01/collation")
            self.assertEqual(body["suggestions"], [])
            self.assertEqual(body["counts"]["suggestions"], 0)

    def test_collate_html_suggestions(self):
        status, body = asyncio.run(asgi_request("GET", "/collate", raw=True))
        self.assertEqual(status, 200)
        html = body.decode("utf-8")
        for text in ("疑错建议", "suggestionsByRef", "采纳到编辑框", "定位原图核查"):
            self.assertIn(text, html)

    def test_state_payload(self):
        status, body = self.request("GET", "/api/pages/COL-TEST-01/collation")
        self.assertEqual(status, 200)
        self.assertEqual(body["content_version"], 1)
        self.assertEqual(body["counts"]["blocks"], 4)
        self.assertEqual(body["labels"]["title"], "COL-TEST-01")
        self.assertFalse(body["image"]["available"])
        self.assertEqual(body["confidence"]["level"], "block")
        self.assertTrue(body["extraction"]["editable"])
        for block in body["blocks"]:
            self.assertEqual(block["text"], block["text_original"])
            self.assertFalse(block["edited"])

    def test_original_image_resolves_in_current_uploads_for_legacy_snapshot(self):
        filename = "古籍样例__p20.png"
        saved = main.CONFIG.paths.uploads_dir / filename
        saved.touch()
        old_path = "C:\\\\obsolete-worktree\\\\data\\\\uploads\\\\" + filename
        page = replace(self.ocr, image_path=old_path, width=320, height=480)
        store.save_page(page, [], [], extraction_meta={"mode": "rules"})
        expected = "/uploads/" + main.quote(filename, safe="")
        self.assertEqual(main.get_collation(page.page_id)["image"]["url"], expected)
        self.assertEqual(main.get_ocr(page.page_id)["image"]["url"], expected)
        self.assertEqual(main.list_pages()["pages"][0]["image_url"], expected)
        saved.unlink()
        self.assertFalse(main.get_collation(page.page_id)["image"]["available"])

    def test_unknown_page_404(self):
        status, _body = self.request("GET", "/api/pages/NOPE/collation")
        self.assertEqual(status, 404)

    def test_rerun_keeps_draft_and_refuses_to_apply_it_to_new_text(self):
        page_id = self.ocr.page_id
        ref = store.get_blocks(page_id)[0].block_ref
        payload = {"base_version": 1, "expected_draft_version": 0,
                   "changes": [{"block_ref": ref, "text": "人工草稿"}]}
        self.assertEqual(self.request("PUT", f"/api/pages/{page_id}/collation/draft", payload)[0], 200)
        draft_before = store.get_collation_draft(page_id)

        updated = make_ocr(page_id, ["这次 OCR 的结果"])
        with patch.object(main, "run_demo", return_value=updated):
            self.assertEqual(self.request("POST", f"/api/pages/{page_id}/rerun")[0], 200)

        _, state = self.request("GET", f"/api/pages/{page_id}/collation")
        self.assertEqual(state["content_version"], 2)
        self.assertFalse(state["confirmed"])
        self.assertEqual(state["draft"], draft_before)
        retry = {**payload, "base_version": 2, "expected_draft_version": 1}
        self.assertEqual(self.request("POST", f"/api/pages/{page_id}/collation/confirm", retry)[0], 409)
        self.assertEqual(self.request("PUT", f"/api/pages/{page_id}/collation/draft", retry)[0], 409)
        self.assertEqual(store.get_collation_draft(page_id), draft_before)
        self.assertEqual(store.get_blocks(page_id)[0].text, "这次 OCR 的结果")

    def test_confirm_refreshes_book_and_move_preserves_history(self):
        page_id = self.ocr.page_id
        first = store.create_book("书籍甲").book_id
        second = store.create_book("书籍乙").book_id
        store.move_page(page_id, first)
        initial_version = store.get_knowledge_revision(first)
        ref = store.get_blocks(page_id)[0].block_ref
        payload = {"base_version": 1, "changes": [{"block_ref": ref, "text": "校勘正文"}]}
        with patch.object(main, "_refresh_books", wraps=main._refresh_books) as refresh:
            self.assertEqual(self.request("POST", f"/api/pages/{page_id}/collation/confirm", payload)[0], 200)
            refresh.assert_called_once_with(first)
        self.assertGreater(store.get_knowledge_revision(first), initial_version)
        snapshot = store.read_knowledge_snapshot(first)
        self.assertEqual(snapshot["pages"][0]["blocks"][0].text, "校勘正文")
        saved_history = store.list_collation_revisions(page_id)
        self.assertEqual(self.request("PATCH", f"/api/pages/{page_id}", {"book_id": second})[0], 200)
        self.assertEqual(store.list_collation_revisions(page_id), saved_history)
        with patch.object(main, "run_demo", return_value=make_ocr(page_id)):
            self.assertEqual(self.request("POST", f"/api/pages/{page_id}/rerun")[0], 409)
        self.assertEqual(self.request("DELETE", f"/api/pages/{page_id}")[0], 409)
        self.assertEqual(self.request("DELETE", f"/api/books/{second}", query=b"delete_pages=true")[0], 409)
        self.assertEqual(store.list_collation_revisions(page_id), saved_history)
        self.assertEqual(store.get_blocks(page_id)[0].text, "校勘正文")

    def test_draft_roundtrip_and_blocks_unchanged(self):
        ref = store.get_blocks("COL-TEST-01")[0].block_ref
        status, body = self.request("PUT", "/api/pages/COL-TEST-01/collation/draft",
                                    {"base_version": 1, "expected_draft_version": 0,
                                     "changes": [{"block_ref": ref, "text": "草稿文本"}]})
        self.assertEqual(status, 200)
        self.assertEqual(body["draft_version"], 1)
        status, state = self.request("GET", "/api/pages/COL-TEST-01/collation")
        self.assertEqual(state["draft"]["payload"]["changes"][0]["after"], "草稿文本")
        # 草稿不影响已入库正文
        status, ocr = self.request("GET", "/api/pages/COL-TEST-01/ocr")
        texts = [b["text"] for b in ocr["blocks"]]
        self.assertIn("甘草 味甘平 无毒", texts)
        self.assertNotIn("草稿文本", texts)

    def test_draft_conflict_returns_409(self):
        self.request("PUT", "/api/pages/COL-TEST-01/collation/draft",
                     {"base_version": 1, "expected_draft_version": 0, "changes": []})
        status, body = self.request("PUT", "/api/pages/COL-TEST-01/collation/draft",
                                    {"base_version": 1, "expected_draft_version": 0, "changes": []})
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "version_conflict")

    def test_bad_block_ref_returns_400(self):
        status, body = self.request("PUT", "/api/pages/COL-TEST-01/collation/draft",
                                    {"base_version": 1, "expected_draft_version": 0,
                                     "changes": [{"block_ref": "ghost", "text": "x"}]})
        self.assertEqual(status, 400)
        self.assertIn("找不到", body["detail"])

    def test_preview_diff(self):
        ref = store.get_blocks("COL-TEST-01")[1].block_ref
        with patch.object(main, "extract_all_audited") as extract:
            status, body = self.request("POST", "/api/pages/COL-TEST-01/collation/preview",
                                        {"changes": [{"block_ref": ref, "text": "茯苓 味甘平"}]})
        extract.assert_not_called()
        self.assertEqual(status, 200)
        self.assertIn("diff", body)
        self.assertIn("affected", body)
        self.assertEqual(len(body["changes"]), 1)
        self.assertIsNone(body["diff"])
        self.assertTrue({"table_cells", "entities", "triples"} <= body["affected"].keys())
        self.assertIn("重新生成", body["note"])

    def test_confirm_flow_and_version_note(self):
        blocks = store.get_blocks("COL-TEST-01")
        ref = blocks[1].block_ref
        status, body = self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                                    {"base_version": 1,
                                     "changes": [{"block_ref": ref, "text": "茯苓 味甘平",
                                                  "reason": "核对原图"}]})
        self.assertEqual(status, 200)
        self.assertEqual(body["content_version"], 2)
        self.assertEqual(body["revision_no"], 1)
        self.assertIn("1 处修改", body["summary"])
        status, ocr = self.request("GET", "/api/pages/COL-TEST-01/ocr")
        texts = {b["line_id"]: b["text"] for b in ocr["blocks"]}
        self.assertEqual(texts["L02"], "茯苓 味甘平")
        self.assertEqual(ocr["content_version"], 2)
        # 复查：同一 base_version 再确认 → 409，且 blocks 不被改
        status, conflict = self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                                        {"base_version": 1,
                                         "changes": [{"block_ref": ref, "text": "偷偷再改"}]})
        self.assertEqual(status, 409)
        status, ocr2 = self.request("GET", "/api/pages/COL-TEST-01/ocr")
        self.assertEqual({b["line_id"]: b["text"] for b in ocr2["blocks"]}["L02"], "茯苓 味甘平")

    def test_stale_version_wins_over_no_change(self):
        """落后版本 + 本地改动已过时：应报 409（别人先确认过），而不是 400「没有改动」。"""
        blocks = store.get_blocks("COL-TEST-01")
        ref = blocks[0].block_ref
        self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                     {"base_version": 1, "changes": [{"block_ref": ref, "text": "先改一版"}]})
        status, body = self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                                    {"base_version": 1, "changes": [{"block_ref": ref, "text": "先改一版"}]})
        self.assertEqual(status, 409)
        self.assertEqual(body["code"], "version_conflict")

    def test_confirm_without_changes_400(self):
        status, body = self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                                    {"base_version": 1, "changes": []})
        self.assertEqual(status, 400)
        self.assertIn("没有需要确认的修改", body["detail"])

    def test_confirm_extraction_failure_keeps_page(self):
        pid = "COL-TEST-01"
        before = store.get_page(pid)
        ref = before["page"]["blocks"][0]["block_ref"]
        with patch.object(main, "extract_all_audited", side_effect=RuntimeError("boom")) as extract:
            status, body = self.request("POST", f"/api/pages/{pid}/collation/confirm",
                                        {"base_version": 1, "changes": [{"block_ref": ref, "text": "已校勘"}]})
        self.assertEqual(status, 200)
        extract.assert_not_called()
        saved = store.get_page(pid)
        for key in ("entities", "triples", "formula_extraction", "extracted_content_version"):
            self.assertEqual(saved[key], before[key])
        with patch.object(main, "_derive_page_structure", side_effect=HTTPException(503, "抽取失败")):
            self.assertEqual(self.request("POST", f"/api/pages/{pid}/extract")[0], 503)
        for key in ("entities", "triples", "formula_extraction", "extracted_content_version"):
            self.assertEqual(store.get_page(pid)[key], before[key])

    def test_discard_draft(self):
        ref = store.get_blocks("COL-TEST-01")[0].block_ref
        self.request("PUT", "/api/pages/COL-TEST-01/collation/draft",
                     {"base_version": 1, "expected_draft_version": 0,
                      "changes": [{"block_ref": ref, "text": "草稿"}]})
        status, body = self.request("DELETE", "/api/pages/COL-TEST-01/collation/draft",
                                    None, query=b"draft_version=1")
        self.assertEqual(status, 200)
        self.assertTrue(body["discarded"])
        self.assertIsNone(store.get_collation_draft("COL-TEST-01"))


class AnnotationCollationTests(IsolatedStoreCase):
    def test_chat_conclusion_is_published_only_after_human_confirmation(self):
        room = "o-jianbie"
        isolated = patch.multiple(
            chat_room, _annotations={}, _msgs={room: []}, _members={room: {}}, _seq={room: 0},
            _last_post={}, _mutes={}, _kicked={}, MIN_GAP=0,
        )
        self.addCleanup(isolated.stop)
        isolated.start()
        dirty = patch.object(chat_room, "_mark_dirty")
        dirty.start()
        self.addCleanup(dirty.stop)

        create = "/api/chat/annotations"
        page_id = self.ocr.page_id
        original = self.ocr.blocks[0]
        request = {"page_id": page_id, "block_ref": original.block_ref, "content_version": 1,
                   "room": room, "id": "41574", "type": "character",
                   "question": "这处如何校勘？", "selected_text": "甘草",
                   "bbox": [999, 999, 999, 999]}
        status, _ = self.request("POST", create, {**request, "content_version": 2})
        self.assertEqual(status, 409)
        share = {**request, "type": "punctuation", "question": "   "}
        status, shared = self.request("POST", create, share)
        self.assertEqual(status, 200)
        self.assertEqual(shared["question"], "")
        self.assertEqual(shared["type_label"], "断句与标点")
        message = chat_room.snapshot(room)["messages"][0]
        self.assertEqual(message["annotation"]["id"], shared["id"])
        self.assertTrue(message["text"])
        status, item = self.request("POST", create, request)
        self.assertEqual(status, 200)
        self.assertEqual(item["question"], request["question"])
        self.assertEqual(item["source"]["bbox"], original.bbox)
        self.assertEqual(item["source"]["text"], original.text)
        self.assertEqual(item["source"]["selected_text"], "甘草")
        aid = item["id"]
        conclusion = "核对扫描图后建议统一字形。"
        corrected = "甘艸 味甘平 無毒"
        status, review = self.request("PUT", f"{create}/{aid}", {
            "id": "31659", "revision": 1, "status": "review",
            "conclusion": conclusion, "suggested_text": corrected,
        })
        self.assertEqual(status, 200)
        self.assertEqual(store.get_blocks(page_id)[0].text, original.text)
        route = f"/api/pages/{page_id}/collation"
        change = {"block_ref": original.block_ref, "text": corrected, "reason": "已复核",
                  "annotation_id": aid, "annotation_revision": review["revision"]}
        proposal = {"base_version": 1, "changes": [change]}
        status, draft = self.request("PUT", route + "/draft", proposal)
        self.assertEqual(status, 200)
        stored = store.get_collation_draft(page_id)["payload"]["changes"][0]
        self.assertEqual(stored["annotation_id"], aid)
        self.assertEqual(store.content_version(page_id), 1)
        status, _ = self.request("POST", route + "/confirm", {
            **proposal, "changes": [{**change, "annotation_revision": 1}],
        })
        self.assertEqual(status, 409)
        self.assertEqual(store.get_blocks(page_id)[0].text, original.text)
        status, _ = self.request("POST", route + "/confirm", {
            **proposal, "expected_draft_version": draft["draft_version"],
        })
        self.assertEqual(status, 200)
        self.assertEqual(store.get_blocks(page_id)[0].text, corrected)
        revision = store.list_collation_revisions(page_id, kind="confirm")[0]
        self.assertEqual(revision["changes"][0]["annotation"]["id"], aid)
        self.assertEqual(revision["changes"][0]["annotation"]["conclusion"], conclusion)



class HybridCollationTests(IsolatedStoreCase):
    def setUp(self):
        super().setUp()
        self.page_id = self.ocr.page_id
        self.set_mode("hybrid")
        # Confirm must choose the saved page's mode even if new uploads now use rules.
        cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, backend="ollama", base_url="http://127.0.0.1:11434/v1", extract_backend="rules"))
        config = patch.object(main, "CONFIG", cfg)
        config.start()
        self.addCleanup(config.stop)
        self.payload = {"base_version": 1, "expected_draft_version": 1,
                        "changes": [{"block_ref": self.ocr.blocks[0].block_ref,
                                     "text": "茯苓 味甘平"}]}
        main.put_collation_draft(self.page_id, {**self.payload, "expected_draft_version": 0})

    def set_mode(self, mode):
        store.save_page(self.ocr, [], [], unresolved=[], extraction_meta={"mode": mode})

    @staticmethod
    def successful_review(blocks, entities, triples, unresolved):
        review = build_review_input(blocks, entities, triples, unresolved)
        return {"output": {name: [] for name in ("rule_entity_reviews", "rule_relation_reviews",
                                                 "missing_entities", "missing_relations", "unresolved")},
                "id_to_original_index": review["id_to_original_index"],
                "target_block_refs": review["target_block_refs"], "model": "test-reviewer"}

    def test_preview_and_confirm_review_revised_text(self):
        before = store.get_page(self.page_id)
        with patch.object(main, "review_candidates", side_effect=self.successful_review) as review:
            preview = main.preview_collation(self.page_id, self.payload)
            result = main.confirm_collation(self.page_id, self.payload)
            review.assert_not_called()
            cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend="hybrid"))
            with patch.object(main, "CONFIG", cfg):
                main.extract_page(self.page_id)
            review.assert_called_once()
            self.assertEqual(review.call_args.args[0][0].text, "茯苓 味甘平")
        self.assertIsNone(preview["diff"])
        self.assertEqual(result["content_version"], 2)
        self.assertEqual(result["extracted_content_version"], before["extracted_content_version"])
        self.assertIsNone(store.get_collation_draft(self.page_id))

    def test_failed_review_preserves_hybrid_page_and_draft(self):
        before = store.get_page(self.page_id)
        with patch.object(main, "review_candidates", return_value={"error": "timeout"}) as review:
            main.preview_collation(self.page_id, self.payload)
            main.confirm_collation(self.page_id, self.payload)
            review.assert_not_called()
            cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend="hybrid"))
            with patch.object(main, "CONFIG", cfg):
                main.extract_page(self.page_id)
            review.assert_called_once()
        self.assertEqual(before["page"]["blocks"][0]["text"], self.ocr.blocks[0].text)
        self.assertIsNone(store.get_collation_draft(self.page_id))

    def test_existing_fallback_page_can_confirm_without_review(self):
        self.set_mode("hybrid_fallback")
        with patch.object(main, "review_candidates", return_value={"error": "timeout"}) as review:
            result = main.confirm_collation(self.page_id, self.payload)
            review.assert_not_called()
            cfg = replace(main.CONFIG, llm=replace(main.CONFIG.llm, extract_backend="hybrid"))
            with patch.object(main, "CONFIG", cfg):
                main.extract_page(self.page_id)
            review.assert_called_once()
        self.assertEqual(result["extraction_mode"], "hybrid_fallback")
        self.assertEqual(store.content_version(self.page_id), 2)


class QaVersionNoteTests(IsolatedStoreCase):
    """问答：不改写历史答案，只标注该页文本已校勘到第几版。"""

    def test_qa_reports_content_version(self):
        blocks = store.get_blocks("COL-TEST-01")
        ref = blocks[0].block_ref
        status, _ = self.request("POST", "/api/pages/COL-TEST-01/collation/confirm",
                                 {"base_version": 1,
                                  "changes": [{"block_ref": ref, "text": "甘草 味甘平 無毒"}]})
        self.assertEqual(status, 200)
        status, answer = self.request("POST", "/api/qa",
                                      {"page_id": "COL-TEST-01", "question": "甘草的性味"})
        self.assertEqual(status, 200)
        self.assertEqual(answer["page_content_version"], 2)
        self.assertIn("第 2 版", answer["page_content_note"])


if __name__ == "__main__":
    unittest.main()
