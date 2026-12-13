"""Regression tests for punctuation-only edits and grounded sentence translation."""

import json
from dataclasses import replace
from unittest.mock import patch
from io import BytesIO
from urllib.parse import unquote
from xml.etree import ElementTree
from zipfile import ZipFile

from app import main, store
from tests.test_collation import IsolatedStoreCase, make_ocr


class PageLayoutTests(IsolatedStoreCase):
    def setUp(self):
        super().setUp()
        self.ocr = make_ocr("scan/book-07", ["是日雨", "舟不得行", "遂留於岸", "次日晴", "乃行"])
        store.save_page(self.ocr)
        self.path = "/api/pages/scan/book-07"
        self.body = {"line_ids": ["L01", "L02", "L03", "L04"], "content_version": 1,
                     "text": "是日雨，舟不得行。\n\n遂留於岸。次日晴。"}

    def test_pinyin_preserves_slots_and_resolves_traditional_phrases(self):
        texts = ["銀行，重慶。A9\n", "藥", "𠀀\ufe00"]
        status, result = self.request("POST", "/api/reading/pinyin", {"texts": texts})
        self.assertEqual(status, 200)
        tones = result["syllables"]
        self.assertEqual(tones[0], ["yín", "háng", "", "chóng", "qìng", "", "", "", ""])
        self.assertEqual(tones[1], ["yào"])
        self.assertEqual(list(map(len, tones)), list(map(len, texts)))
        self.assertEqual(tones[2][-1], "")

    def test_layout_preserves_words_and_maps_a_cross_line_sentence(self):
        bad = {**self.body, "text": self.body["text"].replace("於", "于")}
        self.assertEqual(self.request("PUT", self.path + "/layout", bad)[0], 400)
        self.assertEqual(self.request("PUT", self.path + "/layout",
                                      {**self.body, "line_ids": ["L01", "L03"]})[0], 400)
        status, saved = self.request("PUT", self.path + "/layout", self.body)
        self.assertEqual(status, 200)
        self.assertEqual(saved["sentences"][0]["line_ids"], ["L01", "L02"])
        self.assertTrue(saved["sentences"][1]["new_paragraph"])
        self.assertEqual(store.get_blocks(self.ocr.page_id)[0].text, "是日雨")
        self.assertEqual(self.request("GET", self.path + "/layout")[1]["segments"], [saved])
        self.assertEqual(self.request("PUT", self.path + "/layout", self.body)[1]["revision"], 1)
        self.assertEqual(self.request("PUT", self.path + "/layout",
                                      {**self.body, "text": self.body["text"].replace("，", "。")})[0], 409)

    def test_adjacent_sentences_are_context_only_and_old_layout_cannot_translate(self):
        self.assertEqual(self.request("PUT", self.path + "/layout", self.body)[0], 200)
        payload = {"content_version": 1, "layout_start": "L01", "layout_revision": 1, "sentence_indices": [1]}
        local = replace(main.CONFIG, llm=replace(main.CONFIG.llm, backend="ollama"))
        with patch.object(main, "CONFIG", local), \
                patch.object(main.plain_reading.llm_client, "chat_messages",
                             return_value='{"translation":"于是留在岸边。","glossary":[]}') as model:
            status, result = self.request("POST", self.path + "/plain-reading", payload)
        self.assertEqual(status, 200)
        self.assertEqual(result["lines"][0]["source_line_ids"], ["L03"])
        message = json.loads(model.call_args.args[0][-1]["content"])
        self.assertEqual([row["text"] for row in message["selected_sentences"]], ["遂留於岸。"])
        self.assertEqual(message["context"], {"before": "是日雨，舟不得行。", "after": "次日晴。"})
        store.save_page(self.ocr, collation={"base_version": 1, "changes": []})
        layout = self.request("GET", self.path + "/layout")[1]
        self.assertEqual(layout["segments"], [])
        self.assertEqual(layout["stale"][0]["content_version"], 1)
        self.assertEqual(self.request("POST", self.path + "/plain-reading", payload)[0], 409)


    def test_translates_unconfirmed_low_confidence_text_in_both_source_modes(self):
        ocr = make_ocr("low-confidence-01", ["是日雨", "舟不得行", "遂留於岸", "次日晴"])
        ocr.blocks[0].conf = 0.25
        ocr.blocks[1].conf = 0.95
        store.save_page(ocr)
        path = "/api/pages/" + ocr.page_id
        status, saved = self.request("PUT", path + "/layout", self.body)
        self.assertEqual(status, 200)
        local = replace(main.CONFIG, llm=replace(main.CONFIG.llm, backend="ollama"))
        cases = (
            ({"line_ids": ["L01"]}, "是日雨"),
            ({"layout_start": "L01", "layout_revision": saved["revision"], "sentence_indices": [0]},
             "是日雨，舟不得行。"),
        )
        for selection, original in cases:
            with self.subTest(selection=selection), patch.object(main, "CONFIG", local), patch.object(
                main.plain_reading.llm_client, "chat_messages",
                return_value='{"translation":"当天下雨。","glossary":[]}',
            ) as model:
                status, result = self.request("POST", path + "/plain-reading", {
                    "content_version": 1, **selection,
                })
                self.assertEqual(status, 200)
                self.assertEqual(result["translation"], "当天下雨。")
                self.assertTrue(result["lines"][0]["low_confidence"])
                if "layout_start" in selection:
                    self.assertEqual(result["lines"][0]["source_line_ids"], ["L01", "L02"])
                    self.assertEqual(result["lines"][0]["review_line_ids"], ["L01"])
                payload = json.loads(model.call_args.args[0][-1]["content"])
                lines = payload["selected_sentences"] if isinstance(payload, dict) else payload
                self.assertEqual(lines[0]["text"], original)
                self.assertTrue(lines[0]["low_confidence"])

    def test_full_page_batches_and_save_replace_display_of_previous_spans(self):
        texts = ["是日雨" + "舟不得行" * 105] + ["次日晴乃行"] * 30
        ocr = make_ocr("whole-31", texts)
        store.save_page(ocr)
        path = "/api/pages/whole-31/layout"
        partial = {"content_version": 1, "line_ids": ["L02"], "text": "次日晴，乃行。"}
        self.assertEqual(self.request("PUT", path, partial)[0], 200)
        data = self.request("GET", path)[1]
        self.assertGreater(data["batch_count"], 1)
        self.assertFalse(data["whole_page"])
        local = replace(main.CONFIG, llm=replace(main.CONFIG.llm, backend="ollama"))
        with patch.object(main, "CONFIG", local), patch.object(
            main.page_layout, "suggest", side_effect=lambda blocks: "".join(block["text"] for block in blocks)
        ) as model:
            text = "".join(self.request("POST", path + "/suggest",
                                        {"content_version": 1, "batch_index": index})[1]["text"]
                           for index in range(data["batch_count"]))
        self.assertEqual(text, "".join(texts))
        self.assertTrue(all(sum(len(block["text"]) for block in call.args[0]) <= 380
                            for call in model.call_args_list))
        response, saved = self.request("PUT", path, {"content_version": 1, "whole_page": True,
                                                     "text": "。".join(texts) + "。"})
        self.assertEqual(response, 200)
        self.assertEqual(len(saved["line_ids"]), 31)
        data = self.request("GET", path)[1]
        self.assertTrue(data["whole_page"])
        self.assertEqual(data["segments"], [saved])
        self.assertEqual(len(store.page_layouts(ocr.page_id, 1)[0]), 2)
        with patch.object(main, "CONFIG", local), patch.object(
            main.plain_reading.llm_client, "chat_messages",
            return_value='{"translation":"第二天放晴，便启程。","glossary":[]}'
        ):
            status, result = self.request("POST", "/api/pages/whole-31/plain-reading", {
                "content_version": 1, "layout_start": "L01", "layout_revision": saved["revision"],
                "sentence_indices": [20],
            })
        self.assertEqual(status, 200)
        self.assertEqual(result["lines"][0]["source_line_ids"], ["L21"])



    def test_exports_current_whole_page_as_editable_word(self):
        page_id = "校本&卷一__p003"
        store.save_page(make_ocr(page_id, ["甲<&乙", "丙丁", "戊己"]))
        path = f"/api/pages/{page_id}/layout"
        self.assertEqual(self.request("GET", path + "/export")[0], 409)
        data = {"line_ids": ["L01"], "text": "甲<&乙。", "content_version": 1}
        self.assertEqual(self.request("PUT", path, data)[0], 200)
        self.assertEqual(self.request("GET", path + "/export")[0], 409)
        data = {"whole_page": True, "text": "甲<&乙。\n\n丙丁。\n戊己。", "content_version": 1}
        status, saved = self.request("PUT", path, data)
        self.assertEqual(status, 200)
        response = main.export_page_layout(page_id, content_version=1, revision=saved["revision"])
        self.assertEqual(response.media_type, main.book_export.DOCX_MEDIA_TYPE)
        self.assertIn("断句稿_校本&卷一_第003页.docx", unquote(response.headers["Content-Disposition"]))
        with ZipFile(BytesIO(response.body)) as archive:
            self.assertIsNone(archive.testzip())
            document = ElementTree.fromstring(archive.read("word/document.xml"))
        namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        paragraphs = document.findall(".//w:p", namespace)
        self.assertEqual(
            ["".join(node.text or "" for node in paragraph.findall(".//w:t", namespace))
             for paragraph in paragraphs],
            ["古籍断句稿", "《校本&卷一》，第 003 页", f"正文版本 v1，断句修订 v{saved['revision']}",
             "甲<&乙。", "丙丁。戊己。"],
        )
        self.assertIsNotNone(paragraphs[-1].find(".//w:br", namespace))
        self.assertEqual(self.request("GET", path + "/export", query=b"revision=99")[0], 409)
        store.save_page(make_ocr(page_id, ["甲<&乙", "丙丁", "戊己"]), collation={"base_version": 1, "changes": []})
        self.assertEqual(self.request("GET", path + "/export")[0], 409)

    def test_recover_punctuation_without_adopting_changed_characters(self):
        source = "是日雨舟不得行遂留於岸次日晴乃行至郡城"
        proposed = "是日雨，舟不得行，遂留于岸。次日晴，乃行至郡城。"
        result = main.page_layout.recover_punctuation(source, proposed)
        self.assertEqual(main.page_layout.content_chars(result), source)
        self.assertIn("是日雨，舟不得行，", result)
        self.assertIn("於岸。次日晴", result)

    def test_boundary_fallback_adds_only_valid_marks(self):
        blocks = [{"line_id": f"L{i}", "text": text} for i, text in enumerate(
            ("是日雨", "舟不得行", "遂留於岸"), 1)]
        with patch.object(main.page_layout.llm_client, "chat_messages", side_effect=[
            "模型重写了原文。", '{"1":"，","3":"。","4":"改字"}',
        ]):
            result = main.page_layout.suggest(blocks)
        self.assertEqual(result, "是日雨，舟不得行遂留於岸。")
        self.assertEqual(main.page_layout.sentences(result, blocks)[0]["line_ids"], ["L1", "L2", "L3"])


    def test_catalog_distinguishes_completed_current_page_from_old_and_partial_layouts(self):
        original = ["是日雨", "舟不得行", "遂留於岸"]
        ocr = make_ocr("catalog-whole", original)
        store.save_page(ocr)
        def page_status(page_id):
            status, response = self.request("GET", "/api/layout/pages")
            self.assertEqual(status, 200)
            return next(item for item in response["pages"] if item["page_id"] == page_id)
        self.assertEqual(page_status(ocr.page_id)["status"], "pending")
        path = "/api/pages/catalog-whole/layout"
        partial = {"content_version": 1, "line_ids": ["L02"], "text": "舟不得行。"}
        self.assertEqual(self.request("PUT", path, partial)[0], 200)
        self.assertEqual(page_status(ocr.page_id)["status"], "pending")
        full = {"content_version": 1, "whole_page": True, "text": "是日雨，舟不得行。遂留於岸。"}
        self.assertEqual(self.request("PUT", path, full)[0], 200)
        saved = page_status(ocr.page_id)
        self.assertEqual((saved["status"], saved["sentence_count"]), ("complete", 2))
        store.save_page(ocr, collation={"base_version": 1, "changes": []})
        old = page_status(ocr.page_id)
        self.assertEqual((old["status"], old["sentence_count"]), ("review", 0))


    def test_whole_layout_keeps_previous_text_for_restore(self):
        path = self.path + "/layout"
        original = "是日雨，舟不得行。遂留於岸，次日晴乃行。"
        revised = "是日雨。舟不得行。遂留於岸。次日晴，乃行。"
        payload = {"content_version": 1, "whole_page": True, "text": original}
        status, first = self.request("PUT", path, payload)
        self.assertEqual(status, 200)
        self.assertIsNone(first["previous_text"])
        payload.update(text=revised, expected_revision=first["revision"])
        status, second = self.request("PUT", path, payload)
        self.assertEqual(status, 200)
        self.assertEqual(second["previous_text"], original)
        self.assertEqual(self.request("PUT", path, payload)[1], second)
        self.assertEqual(self.request("GET", path)[1]["segments"][0], second)
        payload.update(text=original, expected_revision=second["revision"])
        status, restored = self.request("PUT", path, payload)
        self.assertEqual(status, 200)
        self.assertEqual(restored["text"], original)
        self.assertEqual(restored["previous_text"], revised)

    def test_sentence_offsets_and_batch_sources_can_render_exact_text(self):
        from app.page_layout import content_chars, sentences

        text = "甲𠀀，乙。\n\n丙丁！"
        blocks = [{"line_id": "L1", "text": "甲𠀀"}, {"line_id": "L2", "text": "乙丙丁"}]
        rows = sentences(text, blocks)
        self.assertEqual([text[row["start"]:row["end"]] for row in rows], ["甲𠀀，乙。", "丙丁！"])
        self.assertEqual(rows[0]["line_ids"], ["L1", "L2"])
        layout = self.request("GET", self.path + "/layout")[1]
        self.assertEqual(len(layout["batch_sources"]), layout["batch_count"])
        self.assertEqual(content_chars("".join(layout["batch_sources"])), "是日雨舟不得行遂留於岸次日晴乃行")


    def test_page_context_uses_only_adjacent_pages_and_only_at_boundaries(self):
        for page_id, texts in (
            ("卷一__p5", ["前頁末句"]),
            ("卷一__p6", ["甲" * 800, "乙" * 450]),
            ("卷一__p7", ["後頁首句"]),
            ("卷二__p7", ["別卷首句"]),
            ("卷一__p9", ["隔頁正文"]),
        ):
            store.save_page(make_ocr(page_id, texts))
        path = "/api/pages/卷一__p6/layout"
        status, result = self.request("GET", path + "/context")
        self.assertEqual(status, 200)
        self.assertEqual(result["neighbors"], {
            "previous": {"page_id": "卷一__p5", "page_no": 5},
            "next": {"page_id": "卷一__p7", "page_no": 7},
        })
        self.assertEqual(self.request("GET", "/api/pages/卷一__p9/layout/context")[1]["neighbors"], {})
        _, layout = self.request("GET", path)
        self.assertGreater(layout["batch_count"], 2)
        local = replace(main.CONFIG, llm=replace(main.CONFIG.llm, backend="ollama"))
        with patch.object(main, "CONFIG", local), patch.object(
            main.page_layout, "suggest", side_effect=lambda blocks, **kwargs: "".join(block["text"] for block in blocks)
        ) as model:
            for batch, context in ((0, True), (1, True), (layout["batch_count"] - 1, True), (0, False)):
                status, suggested = self.request("POST", path + "/suggest", {
                    "content_version": 1, "batch_index": batch, "with_page_context": context,
                })
                self.assertEqual(status, 200)
                self.assertEqual(main.page_layout.content_chars(suggested["text"]),
                                 main.page_layout.content_chars(layout["batch_sources"][batch]))
        self.assertEqual([call.kwargs for call in model.call_args_list], [
            {"context": {"previous_page_end": "前頁末句"}}, {},
            {"context": {"next_page_start": "後頁首句"}}, {},
        ])
