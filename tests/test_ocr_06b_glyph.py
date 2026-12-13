import unittest
from ocr.character_alignment import align_region, align_page_regions
from tests.test_ocr_batch03_alignment import region, signal
class GlyphEvidence(unittest.TestCase):
    def test_valley_separates_boxes_without_verifying_glyphs(self):
        row=region("甲乙丙", [(5,44),(44,82),(101,144)])
        row.update(uncertainty_reasons=["supported_ink_valley"], windows=[[0,190,0,190]],
                   ctc_reason="ctc_budget_exhausted")
        row["count_evidence"][0]["geometry"]={"splits":[[5,44,82,.3,0,True]]}
        a=align_region(row)
        self.assertEqual([i["bbox"][1] for i in a],[5,44,101])
        self.assertEqual([i["character_doubt"] for i in a],["joined_ink_glyph_unverified"]*2+[None])
        self.assertEqual(a[1]["glyph_evidence_status"],"ctc_budget_exhausted")
        row["ctc_reason"]=None
        a=align_region(row,[signal("甲",24)])
        self.assertEqual([i["character_doubt"] for i in a],[None,"joined_ink_glyph_unverified",None])
        self.assertEqual(a[1]["glyph_evidence_status"],"no_matching_spatial_anchor")
        a=align_region(row,[signal("甲",24),signal("乙",65,.55)])
        self.assertEqual(a[1]["character_doubt"],"low_ctc_probability")
        a=align_region(row,[signal("甲",24),signal("丁",65)])
        self.assertEqual(a[1]["character_doubt"],"conflicting_ctc_character")
        row["ctc_reason"]="ctc_no_usable_spatial_signal"
        self.assertEqual(align_region(row)[1]["glyph_evidence_status"],row["ctc_reason"])
    def test_repeated_glyphs_keep_monotone_positions(self):
        row=region("甲甲",[(10,50),(70,118)])
        a=align_region(row,[signal("甲",30),signal("甲",93)])
        self.assertEqual([i["bbox"][1] for i in a],[10,70])
        self.assertTrue(all(i["character_doubt"] is None for i in a))
if __name__=="__main__": unittest.main(verbosity=2)
