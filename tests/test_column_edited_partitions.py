"""Corrected H1 leaves use exact text partitions, never a fabricated glyph box."""
import copy
import tempfile
import unittest
from pathlib import Path

from app import main, store
from app.schemas import OCRResult
from app.semantic_source import adapt, Locations
from ocr.h1_v2.column_alignment import derive, locate
from tests.test_column_alignment import fixture
from tests.test_collation import IsolatedStoreCase


class EditedLeaf(unittest.TestCase):
    def setUp(self):
        self.page,self.png = fixture()
        self.block, = self.page["blocks"]
        self.old = self.block["text"]
        self.orig = derive(self.page,[self.block],1,self.png)

    def test_lost_separator_uses_parent_and_preserves_others(self):
        current = self.block["text"] = self.old.replace("子丑\n二", "子校二")
        unchanged = copy.deepcopy(self.page)
        align = derive(self.page, [self.block], 2, self.png)
        self.assertEqual(self.page, unchanged)
        first, merged = align["columns"]
        self.assertEqual(first["original_quad"],self.orig["columns"][0]["original_quad"])
        self.assertEqual(merged["merged_columns"], ["R02","R03"])
        self.assertEqual(merged["location_level"],"half")
        self.assertTrue(merged["review_required"])
        self.assertIsNone(merged["original_bbox"])
        self.assertIsNone(merged["original_quad"])
        self.assertIsNone(merged["deskew_bbox"])
        self.assertEqual(merged["source_ranges"],[[7,len(current)]])
        self.assertTrue(all(x is None for x in align["maps"]["test:b"]["current_to_original"][7:]))
        for quote,level in [("𠀀","column"), ("校", "half"), ("子校二","half"), ("二三","half")]:
            q = locate(align,[self.block],page_id="test",block_ref="test:b",quote=quote,content_version=2)
            self.assertEqual(q["location_level"],level)
        self.assertEqual(self.orig,derive(fixture()[0],fixture()[0]["blocks"],1,self.png))

    def test_interior_extra_line_and_per_column_ocr_baseline(self):
        current = self.block["text"] = self.old.replace("子丑","子\n校丑")
        align = derive(self.page,[self.block],2,self.png)
        self.assertEqual([len(c["source_ranges"]) for c in align["columns"]],[1,2,1])
        sample = self.adapt()
        self.assertEqual(len(sample["blocks"]),3)
        self.assertEqual("".join(b["text"] for b in sample["blocks"]),current)
        self.assertEqual("".join(b["text_original"] for b in sample["blocks"]),self.old)

    def adapt(self):
        p = dict(self.page,content_version=2,page_no=1,is_demo=False)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.png"
            path.write_bytes(self.png)
            return adapt(dict(stamp="temp",book_id="fake",
                              pages=[(p,[self.block],path,p["layout"]["detail"]["image_sha256"])]))

    def test_merge_has_exact_parent_offsets_unavailable_subcolumn_geometry(self):
        self.block["text"] = self.old.replace("丑\n二", "𠀀二")
        sample = self.adapt()
        first,last = sample["blocks"]
        loc = Locations(sample)
        self.assertEqual(loc.resolve(first["block_ref"],0,1)["precision"],"column")
        pos = last["text"].index("𠀀")
        proof = loc.resolve(last["block_ref"],pos,pos+2)
        self.assertEqual(proof["precision"],"half")
        self.assertEqual(proof["quote"],"𠀀二")
        self.assertEqual(self.block["text"][proof["start"]:proof["end"]],proof["quote"])
        self.assertEqual(proof["bbox"],self.block["bbox"])


class CollateAgain(IsolatedStoreCase):
    def test_confirm_parent_then_edit_remaining_column(self):
        page,png = fixture()
        image = Path(main.CONFIG.paths.uploads_dir)/"test.png"
        image.write_bytes(png)
        page["image_path"] = str(image)
        store.save_page(OCRResult.from_dict(page),[],[],unresolved=[])
        endpoint = "/api/pages/test/collation"
        original = page["blocks"][0]["text"]
        current = original.replace("子丑\n二","子校二")
        def submit(key,text):
            _,state = self.request("GET",endpoint)
            status, result = self.request("POST",endpoint+"/confirm",{
                "base_version":state["content_version"], "changes":[{"block_ref":key,"text":text}]})
            self.assertEqual(status,200,result)
            return self.request("GET",endpoint)[1]["editor_blocks"]
        first,merged = submit("test:b",current)
        self.assertFalse(merged["locatable"])
        saved = store.get_page("test")["page"]["layout"]["detail"]["collated_columns"]["test:b"]
        self.assertEqual(saved["text"],current)
        restored = submit("test:b",original)
        self.assertEqual([r["column_id"] for r in restored],["R01","R02","R03"])
        first,merged = submit("test:b",current)
        again,other = submit(first["block_ref"],"新首列")
        self.assertEqual(again["text"],"新首列")
        self.assertEqual(other["text"],merged["text"])
        self.assertFalse(other["locatable"])
        self.assertEqual(store.get_blocks("test")[0].text_original,original)
        restored = submit("test:b",original)
        self.assertEqual([r["column_id"] for r in restored],["R01","R02","R03"])
        self.assertTrue(all(r["locatable"] for r in restored))
        saved = store.get_page("test")["page"]["layout"]["detail"]["collated_columns"]
        self.assertNotIn("test:b",saved)
