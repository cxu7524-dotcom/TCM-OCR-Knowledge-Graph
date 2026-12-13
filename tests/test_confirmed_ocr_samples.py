import unittest
from tools.export_confirmed_ocr_samples import build_manifest, same_edition_glyphs


class ConfirmedSamplesTests(unittest.TestCase):
    def setUp(self):
        self.row=dict(book_id="book",version_id="edition",page_id="p",image_sha256="a"*64,
                      image_reference="scan.png",bbox=[0,0,10,10],corrected_text="甲",
                      sample_type="single_char",human_confirmed=True,character_bbox_confirmed=True)

    def test_dedup_and_human_filter(self):
        out=build_manifest([self.row,self.row,dict(self.row,human_confirmed=False)])
        self.assertEqual(out["rejected"],{"duplicate":1,"not_human_confirmed":1})
        self.assertEqual(len(same_edition_glyphs(out,"book","edition","甲")),1)
        self.assertEqual(same_edition_glyphs(out,"book","different","甲"),[])

    def test_book_does_not_cross_splits(self):
        out=build_manifest([self.row,dict(self.row,image_sha256="b"*64)])
        self.assertEqual(len({s["split"] for s in out["samples"]}),1)

    def test_conflicting_labels_rejected(self):
        with self.assertRaises(ValueError):
            build_manifest([self.row,dict(self.row,corrected_text="乙")])

    def test_unconfirmed_character_box_rejected(self):
        out=build_manifest([dict(self.row,character_bbox_confirmed=False)])
        self.assertEqual(out["samples"],[])
