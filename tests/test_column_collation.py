"""H1-v2 collation uses physical columns but keeps parent OCR references intact."""
from pathlib import Path

from app import main, store
from app.schemas import OCRResult
from tests.test_collation import IsolatedStoreCase
from tests.test_column_alignment import fixture


class ColumnCollationTests(IsolatedStoreCase):
    url = "/api/pages/test/collation"

    def setUp(self):
        super().setUp()
        page, png = fixture()
        image = Path(main.CONFIG.paths.uploads_dir) / "test.png"
        image.write_bytes(png)
        page["image_path"] = str(image)
        self.original = page["blocks"][0]["text"]
        store.save_page(OCRResult.from_dict(page), [], [], unresolved=[])

    def read(self):
        code, data = self.request("GET", self.url)
        self.assertEqual(code, 200, data)
        rows = data.get("editor_blocks", data["blocks"])
        self.assertEqual([b["line_id"] for b in rows], ["R01", "R02", "R03"])
        return data, rows

    def test_save_reload_and_edit_again(self):
        state, rows = self.read()
        first, second, third = rows
        self.assertGreater(first["bbox"][0], second["bbox"][0])
        self.assertEqual(second["text"], self.original.splitlines()[1])
        self.assertEqual(second["parent_block_ref"], "test:b")
        edits = [{"block_ref": second["block_ref"], "text": "𠀀甲\n新增\n乙", "reason": "核图"},
                 {"block_ref": third["block_ref"], "text": "七"}]
        payload = {"base_version": state["content_version"], "expected_draft_version": 0, "changes": edits}
        code, draft = self.request("PUT", self.url + "/draft", payload)
        self.assertEqual(code, 200, draft)
        state, _ = self.read()
        self.assertEqual(store.get_blocks("test")[0].text, self.original)
        self.assertEqual(state["draft"]["payload"]["changes"][0]["block_ref"], second["block_ref"])
        payload["expected_draft_version"] = draft["draft_version"]
        code, preview = self.request("POST", self.url + "/preview", payload)
        self.assertEqual(code, 200, preview)
        self.assertEqual(preview["changes"][0]["block_ref"], "test:b")
        code, result = self.request("POST", self.url + "/confirm", payload)
        self.assertEqual(code, 200, result)
        state, after = self.read()
        self.assertEqual([b["text"] for b in after], [first["text"], "𠀀甲\n新增\n乙", "七"])
        self.assertEqual([b["text_original"] for b in after], self.original.splitlines())
        self.assertEqual([b["bbox"] for b in after], [b["bbox"] for b in rows])
        self.assertEqual(self.request("POST", self.url + "/confirm", payload)[0], 409)
        self.assertIsNone(state["draft"])
        code, result = self.request("POST", self.url + "/confirm", {
            "base_version": state["content_version"],
            "changes": [{"block_ref": first["block_ref"], "text": "甲"}]})
        self.assertEqual(code, 200, result)
        self.assertEqual(self.read()[1][1]["text"], "𠀀甲\n新增\n乙")
        block, = store.get_blocks("test")
        self.assertEqual(block.text, "甲\n𠀀甲\n新增\n乙\n七")
        self.assertEqual(block.text_original, self.original)
        self.assertEqual(block.block_ref, "test:b")

    def test_marks_only_affect_their_column(self):
        state, rows = self.read()
        for row in rows[:2]:
            code, result = self.request("PUT", self.url + "/review", {
                "base_version": state["content_version"], "scope": "column", "key": row["block_ref"],
                "status": "confirmed", "expected_revision": 0})
            self.assertEqual(code, 200, result)
        payload = {"base_version": state["content_version"],
                   "changes": [{"block_ref": rows[1]["block_ref"], "text": "新字"}]}
        self.assertEqual(self.request("POST", self.url + "/confirm", payload)[0], 200)
        state, rows = self.read()
        marks = state["reviews"]["column"]
        self.assertEqual(marks[rows[0]["block_ref"]]["status"], "confirmed")
        self.assertEqual(marks[rows[1]["block_ref"]]["status"], "pending")
        self.assertNotIn(rows[2]["block_ref"], marks)
        page = next(row for row in store.list_pages() if row["page_id"] == "test")
        self.assertEqual((page["review_checked"], page["review_pending"], page["review_total"]), (1, 1, 3))

    def test_legacy_edit_keeps_original_geometry(self):
        state, rows = self.read()
        code, result = self.request("POST", self.url + "/confirm", {
            "base_version": state["content_version"], "changes": [
                {"block_ref": "test:b", "text": self.original.replace("子丑", "校勘后")}]})
        self.assertEqual(code, 200, result)
        _, current = self.read()
        self.assertEqual(current[1]["text"], "甲乙丙丁校勘后")
        self.assertEqual(current[1]["bbox"], rows[1]["bbox"])

    def test_whole_block_is_reviewed_only_when_every_column_is_checked(self):
        state, rows = self.read()
        for i, row in enumerate(rows):
            payload = {"scope": "column", "key": row["block_ref"], "status": "confirmed",
                       "expected_revision": 0, "base_version": state["content_version"]}
            self.assertEqual(self.request("PUT", self.url + "/review", payload)[0], 200)
            self.assertEqual("test:b" in store.get_human_confirmed_block_fingerprints("test"), i == 2)
        code, _ = self.request("PUT", self.url + "/review", {
            **payload, "status": "pending", "expected_revision": 1})
        self.assertEqual(code, 200)
        self.assertNotIn("test:b", store.get_human_confirmed_block_fingerprints("test"))

    def test_dismiss_restore_and_revision_conflict(self):
        state, rows = self.read()
        payload = {"scope": "column", "base_version": state["content_version"], "key": rows[1]["block_ref"],
                   "status": "pending", "expected_revision": 0}
        for revision, status in enumerate(("pending", "dismissed", "pending", "confirmed")):
            payload.update(expected_revision=revision, status=status)
            self.assertEqual(self.request("PUT", self.url + "/review", payload)[0], 200)
            self.assertEqual(self.request("PUT", self.url + "/review", payload)[0], 409)
            fresh, _ = self.read()
            self.assertEqual(fresh["reviews"]["column"][payload["key"]]["status"], status)
            self.assertEqual(fresh["blocks"], state["blocks"])
            self.assertEqual(fresh["content_version"], state["content_version"])
        payload["key"] = "column:unknown"
        self.assertEqual(self.request("PUT", self.url + "/review", payload)[0], 400)

    def test_bad_requests_cannot_replace_a_parent_by_accident(self):
        state, rows = self.read()
        edit = {"block_ref": rows[0]["block_ref"], "text": "改"}
        for changes in [[edit, edit], [{**edit, "text": " "}], [edit, {"block_ref": "test:b", "text": "整块"}],
                        [{**edit, "block_ref": "column:bad"}]]:
            code, _ = self.request("POST", self.url + "/confirm", {
                "base_version": state["content_version"], "changes": changes})
            self.assertEqual(code, 400)
        self.assertEqual(store.get_blocks("test")[0].text, self.original)
