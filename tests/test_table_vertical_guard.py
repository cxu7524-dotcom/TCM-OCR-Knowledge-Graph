# -*- coding: utf-8 -*-
"""后处理表格补格的版面方向护栏。"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from PIL import Image

from app.schemas import Block
from ocr import pipeline, table


PID = "P-GUARD"
SKIP_NOTE = "表格补格：竖排正文页跳过"
RESTORE_SKIP_NOTE = "表格还原：竖排正文页跳过"


def make_blocks():
    # 五行两列，末行缺一格；左列短块也可触发整格重识别。
    cells = [("當歸", 100, 100), ("三錢", 300, 100),
             ("川芎", 100, 200), ("二錢", 300, 200),
             ("白芍", 100, 300), ("三錢", 300, 300),
             ("熟地", 100, 400), ("四錢", 300, 400),
             ("草", 100, 500)]
    return [Block(page_id=PID, bbox=[x, y, x + 40, y + 40],
                  line_id=f"R{i:03d}", quote=text, source_hash=f"h{i}",
                  text=text, text_norm=text, kind="text", conf=0.9,
                  block_ref=f"{PID}:R{i:03d}")
            for i, (text, x, y) in enumerate(cells, 1)]


class TestTableVerticalGuard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.image_path = str(Path(self.tmp.name) / "page.png")
        Image.new("RGB", (500, 600), "white").save(self.image_path)
        self.blocks = make_blocks()
        self.notes = []
        config = SimpleNamespace(ocr=SimpleNamespace(
            table_enabled=True, correct_enabled=False, normalize_enabled=False))
        config_patch = mock.patch.object(pipeline, "CONFIG", config)
        config_patch.start()
        self.addCleanup(config_patch.stop)

    def run_page(self, direction, **kwargs):
        lay = SimpleNamespace(direction=direction, cols=[1, 2], note="测试")
        with mock.patch.object(pipeline.layout, "analyze_layout", return_value=(self.blocks, lay)):
            return pipeline._postprocess(self.blocks, PID, self.notes, False,
                                         image_path=self.image_path, **kwargs)

    def test_vertical_fragments_skip_fill(self):
        rows = table.cluster_rows(self.blocks)
        self.assertGreaterEqual(len(rows), 2)
        self.assertGreaterEqual(sum(map(len, rows)) / len(rows), 1.8)
        original = [(b.line_id, b.text, b.quote) for b in self.blocks]
        with (mock.patch.object(table, "fill_missing_cells", wraps=table.fill_missing_cells) as fill,
              mock.patch.object(table, "_recognize_cell", return_value=("乱码长串乱码长串", 0.99)),
              mock.patch.object(table, "restore_tables", wraps=table.restore_tables) as restore):
            blocks, _, tables = self.run_page("vertical-rtl")
        fill.assert_not_called()
        restore.assert_not_called()
        self.assertEqual(tables, [])
        self.assertFalse(any(b.line_id.startswith("C") or b.kind == "table_cell" for b in blocks))
        self.assertEqual([(b.line_id, b.text, b.quote) for b in blocks], original)
        self.assertIn(SKIP_NOTE, self.notes)
        self.assertIn(RESTORE_SKIP_NOTE, self.notes)

    def test_explicit_vertical_table_allows_fill(self):
        with (mock.patch.object(table, "fill_missing_cells", wraps=table.fill_missing_cells) as fill,
              mock.patch.object(table, "_recognize_cell", return_value=("甘草", 0.99)),
              mock.patch.object(table, "restore_tables", wraps=table.restore_tables) as restore):
            blocks, _, tables = self.run_page("vertical-rtl", has_explicit_table_region=True)
        fill.assert_called_once_with(self.image_path, self.blocks, PID)
        restore.assert_called_once_with(blocks, PID)
        self.assertTrue(tables)
        self.assertNotIn(SKIP_NOTE, self.notes)
        self.assertNotIn(RESTORE_SKIP_NOTE, self.notes)

    def test_horizontal_table_fills_and_restores(self):
        with (mock.patch.object(table, "fill_missing_cells", wraps=table.fill_missing_cells) as fill,
              mock.patch.object(table, "_recognize_cell", return_value=("一錢", 0.99)),
              mock.patch.object(table, "restore_tables", wraps=table.restore_tables) as restore):
            blocks, _, tables = self.run_page("horizontal-ltr")
        fill.assert_called_once_with(self.image_path, self.blocks, PID)
        restore.assert_called_once_with(blocks, PID)
        added = [b for b in blocks if b.line_id.startswith("C")]
        self.assertEqual(len(added), 1)
        self.assertEqual((added[0].kind, added[0].text), ("table_cell", "一錢"))
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].rows, [["當歸", "三錢"], ["川芎", "二錢"],
                                          ["白芍", "三錢"], ["熟地", "四錢"],
                                          ["一錢", "一錢"]])
        self.assertEqual(tables[0].cell_refs, [
            [f"{PID}:R001", f"{PID}:R002"], [f"{PID}:R003", f"{PID}:R004"],
            [f"{PID}:R005", f"{PID}:R006"], [f"{PID}:R007", f"{PID}:R008"],
            [f"{PID}:R009", f"{PID}:C001"],
        ])
        self.assertNotIn(SKIP_NOTE, self.notes)
        self.assertNotIn(RESTORE_SKIP_NOTE, self.notes)


if __name__ == "__main__":
    unittest.main()
