"""CPU-only contract tests. No app startup, page store, model or project data."""
import copy
import hashlib
import json
import unittest

import cv2
import numpy as np

from app.ocr_columns import column_payload
from ocr.h1_v2._column_dp import align
from ocr.h1_v2.column_alignment import RELATIONS, derive, locate, offsets


def fixture():
    image = np.full((340, 260), 250, np.uint8)
    for x in [45, 125, 205]:
        for y in range(35, 292, 44):
            cv2.putText(image, "H", (x-17, y+22), cv2.FONT_HERSHEY_DUPLEX, 1.2, 10, 3)
    data = cv2.imencode(".png", image)[1].tobytes()
    base = "𠀀甲乙丙丁子\n甲乙丙丁子丑\n二三四五六七"
    block = dict(page_id="test", block_ref="test:b", line_id="b", bbox=[0, 0, 260, 340],
                 text=base, text_original=base, source_hash="old", reading_order=0, conf=0)
    r = dict(half_id="h", side="right", accepted_for_main_text=True, region_type="body", region_id="body",
             original_quad=[[0,0],[260,0],[260,340],[0,340]], block_ref="test:b",
             half_size=[260,340], forward_transform=np.eye(3).tolist(), inverse_transform=np.eye(3).tolist(),
             raw_text=base.replace("\n","<left|far_up>")+"<|endoftext|>", parsed_text=base,
             column_boxes_deskew=[[x,0,x+80,340] for x in [5,85,165]])
    page = dict(engine="h1_v2", page_id="test", width=260, height=340, blocks=[block],
                layout=dict(detail=dict(image_sha256=hashlib.sha256(data).hexdigest(),raw_regions=[r])))
    return page, data


class ColumnEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.page, self.data = fixture()
        self.blocks = self.page["blocks"]
        self.r = self.page["layout"]["detail"]["raw_regions"][0]
        self.a = derive(self.page, self.blocks, 2, self.data)

    def query(self, **kwargs):
        return locate(self.a, self.blocks, page_id="test", block_ref="test:b", **kwargs)

    def test_normal_order_and_identity(self):
        self.assertEqual([c["column_id"] for c in self.a["columns"]], ["R01","R02","R03"])
        self.assertTrue(all(c["location_level"]=="column" for c in self.a["columns"]))
        self.assertEqual(self.a, json.loads(json.dumps(self.a,allow_nan=False)))
        self.assertEqual(self.page, fixture()[0])

    def test_all_relations_and_strip(self):
        self.assertEqual(len(RELATIONS),24)
        for rel in RELATIONS:
            raw=" 甲<"+rel+">𠀀\r\n<|endoftext|>"
            a=offsets(raw," 甲\n𠀀\n","甲\n𠀀","甲\n𠀀")
            self.assertEqual(a["fragments"][1]["relation"],rel)
            self.assertEqual(a["block_in_parsed"],[1,4])
            self.assertEqual(a["search_to_block"],[0,2])
            self.assertEqual(raw[slice(*a["parsed_to_raw"][3])],"𠀀")

    def test_repeated_nonbmp_and_multibox(self):
        self.assertEqual(self.query(quote="甲乙")["location_level"],"half")
        self.assertEqual(self.query(quote="甲乙",block_raw_range=[7,9])["evidence_boxes"][0]["column_id"],"R02")
        self.assertEqual(len(self.query(quote="子甲",block_raw_range=[5,8])["evidence_boxes"]),2)
        self.assertEqual(self.query(quote="𠀀",block_raw_range=[0,1])["location_level"],"column")
        self.assertEqual(self.query(quote="𠀀",block_raw_range=[0,2])["location_level"],"half")

    def test_bad_ranges_and_version(self):
        for span in [[0,0],[-1,2],[0,100],[True,2],[6,7]]:
            self.assertEqual(self.query(block_raw_range=span)["location_level"],"half")
        self.assertEqual(self.query(content_version=1,quote="丑")["review_reason"],"stale_version")

    def test_legacy_edit_insert_remove_replace_keeps_physical_columns(self):
        original = self.blocks[0]["text"]
        for s in [original+"壹",original[1:],original.replace("丙","壹")]:
            self.blocks[0]["text"]=s
            self.assertEqual(self.query(quote="丑")["location_level"],"half")
            a=derive(self.page,self.blocks,3,self.data)
            self.assertEqual([c["column_id"] for c in a["columns"]], ["R01","R02","R03"])
            self.assertEqual([c["fragments"][0]["text"] for c in a["columns"]],s.split("\n"))
            for old,c in zip(self.a["columns"],a["columns"]):
                self.assertEqual(c["original_quad"],old["original_quad"])
                self.assertEqual(c["original_range"],old["source_ranges"][0])
                start,end=c["source_ranges"][0]
                self.assertEqual(s[start:end],c["fragments"][0]["text"])
            q=locate(a,self.blocks,page_id="test",block_ref="test:b",quote="丑")
            self.assertEqual(q["evidence_boxes"][0]["column_id"],"R02")
            self.assertNotEqual(a["identity"], self.a["identity"])

    def test_saved_multiline_column_overrides_line_count(self):
        block=self.blocks[0]
        old=block["text"]
        current=block["text"]=old[:7]+"𠀀校\n勘"+old[13:]
        entry=dict(text=current,original=old,spans={"R01":[0,6],"R02":[7,11],"R03":[12,18]})
        self.page["layout"]["detail"]["collated_columns"]={"test:b":entry}
        snapshot=copy.deepcopy(self.page)
        a=derive(self.page,self.blocks,3,self.data)
        self.assertEqual(snapshot,self.page)
        self.assertEqual([c["original_range"] for c in a["columns"]],[[0,6],[7,13],[14,20]])
        self.assertEqual(a["columns"][1]["source_ranges"],[[7,9],[10,11]])
        self.assertEqual(a["columns"][2]["source_ranges"],[[12,18]])
        self.assertEqual(a["columns"][2]["fragments"][0]["raw_range"],
                         self.a["columns"][2]["fragments"][0]["raw_range"])
        self.assertIsNone(a["columns"][1]["fragments"][0]["raw_range"])
        self.assertEqual(a["maps"]["test:b"]["current_to_original"][12:],list(range(14,20)))
        self.assertEqual(a["maps"]["test:b"]["current_to_original"][7:11],[None]*4)
        q=locate(a,self.blocks,page_id="test",block_ref="test:b",quote="校勘二")
        self.assertEqual([b["column_id"] for b in q["evidence_boxes"]],["R02","R03"])
        self.assertEqual(q["source_ranges"],[[8,13]])
        self.assertEqual(a,json.loads(json.dumps(a,allow_nan=False)))

    def test_multifragment_column_can_be_revised_and_joined(self):
        block=self.blocks[0]
        self.r["raw_text"]=self.r["raw_text"].replace("子丑","子<right|down>丑")
        old=block["text_original"]=self.r["parsed_text"]=block["text"].replace("子丑","子\n丑")
        block["text"]=old.replace("子\n丑","子\n壹兩")
        a=derive(self.page,self.blocks,3,self.data)
        self.assertEqual(a["columns"][1]["original_range"],[7,14])
        self.assertEqual(a["columns"][1]["source_ranges"],[[7,12],[13,15]])
        current=block["text"]=old.replace("子\n丑","子壹兩")
        entry=dict(text=current,original=old,spans={"R01":[0,6],"R02":[7,14],"R03":[15,21]})
        self.page["layout"]["detail"]["collated_columns"]={"test:b":entry}
        b=derive(self.page,self.blocks,4,self.data)
        self.assertEqual(b["columns"][1]["source_ranges"],[[7,14]])
        self.assertEqual(b["columns"][1]["original_quad"],a["columns"][1]["original_quad"])
        self.assertEqual(b["columns"][2]["fragments"][0]["text"],"二三四五六七")
        # Returning to the original string may still move a short note to
        # another column. The explicitly saved placement remains authoritative.
        block["text"]=old
        entry.update(text=old,spans={"R01":[0,6],"R02":[7,12],"R03":[13,21]})
        c=derive(self.page,self.blocks,5,self.data)
        self.assertEqual(c["columns"][2]["source_ranges"],[[13,14],[15,21]])
        self.assertEqual(c["columns"][2]["original_range"],[15,21])

    def test_edits_do_not_clear_uncertain_geometry_or_bypass_raw_checks(self):
        self.r["column_boxes_deskew"].insert(1,self.r["column_boxes_deskew"][1])
        old=derive(self.page,self.blocks,2,self.data)
        self.blocks[0]["text"]+="校"
        new=derive(self.page,self.blocks,3,self.data)
        self.assertGreater(old["review_count"],0)
        for key in ["column_id","review_required","alignment_reasons","location_level","original_quad"]:
            self.assertEqual([c[key] for c in old["columns"]],[c[key] for c in new["columns"]])
        self.assertEqual(derive(self.page,self.blocks,3,b"other")["columns"][0]["alignment_reasons"],
                         ["image_unavailable"])
        self.r["raw_text"]+="丙"
        self.assertEqual(derive(self.page,self.blocks,3,self.data)["columns"][0]["alignment_reasons"],
                         ["raw_block_mismatch"])

    def test_unsafe_or_missing_partition_does_not_guess(self):
        block=self.blocks[0]
        old=block["text"]
        current=block["text"]=old[:7]+"𠀀校\n勘"+old[13:]
        spans={"R01":[0,6],"R02":[7,11],"R03":[12,18]}
        entry=dict(text=current,original=old,spans=spans)
        for bad in [None,dict(entry,text="stale"),dict(entry,original="wrong"),
                    dict(entry,spans={}),dict(entry,spans={**spans,"R02":[7,8]}),
                    dict(entry,spans={**spans,"R02":[6,11]}),
                    dict(entry,spans={**spans,"R01":[False,6]})]:
            self.page["layout"]["detail"]["collated_columns"]={"test:b":bad}
            a=derive(self.page,self.blocks,3,self.data)
            self.assertEqual(a["columns"][0]["display_text"],current)
            self.assertEqual(a["columns"][0]["alignment_reasons"],["edited_text"])
            q=locate(a,self.blocks,page_id="test",block_ref="test:b",quote="校")
            self.assertEqual(q["location_level"],"half")

    def test_image_geometry_and_legacy_fallback(self):
        for img in [b"",b"other"]:
            a=derive(self.page,self.blocks,2,img)
            self.assertNotEqual(a["identity"],self.a["identity"])
            self.assertEqual(a["columns"][0]["location_level"],"half")
        del self.r["column_boxes_deskew"]
        a=derive(self.page,self.blocks,2,self.data)
        self.assertNotEqual(a["identity"],self.a["identity"])
        self.assertEqual(a["columns"][0]["parent_bbox"],self.blocks[0]["bbox"])
        for engine in ("legacy","v2"):
            self.assertEqual(column_payload({"engine":engine},[],1,lambda _: self.fail()),{})

    def test_unmapped_text_and_duplicate_region(self):
        self.r["raw_text"]+="丙"
        self.assertEqual(derive(self.page,self.blocks,2,self.data)["review_count"],1)
        self.page["layout"]["detail"]["raw_regions"].append(copy.deepcopy(self.r))
        self.assertEqual(derive(self.page,self.blocks,2,self.data)["columns"][0]["location_level"],"half")

    def test_conflicting_geometry(self):
        self.r["column_boxes_deskew"].insert(1,self.r["column_boxes_deskew"][1])
        a=derive(self.page,self.blocks,2,self.data)
        self.assertTrue(all(c["review_required"] for c in a["columns"] if c["deskew_bbox"]==[85,0,165,340]))
        self.r["inverse_transform"][0][2]=10
        self.assertEqual(derive(self.page,self.blocks,2,self.data)["columns"][0]["location_level"],"half")

    def test_intervening_noise_and_unread_ink(self):
        def solve(occupied):
            cols=[dict(probe=[0,0,80,300], features=dict(clear=o>0,occupied=o)) for o in occupied]
            pieces=[dict(text="123456",relation=r) for r in ("","left|far_up")]
            return list(align(cols,pieces,dict(pitch=80)))
        self.assertEqual([x[3] for x in solve([245,0,240])],["MATCH","SKIP_COLUMN","MATCH"])
        self.assertIn("UNMATCHED_GEOMETRY",[x[3] for x in solve([245,38,240])])

    def test_two_tracks_short_title_and_left_up(self):
        cols=[dict(probe=[0,0,80,400], features=dict(clear=True,occupied=o)) for o in (105,300)]
        pieces=[dict(text=s,relation=r) for s,r in [("甲乙丙",""),("一二三四五六七","left|up"),
                 ("三","right|down"),("分","left"),("半","left|up")]]
        result=list(align(cols,pieces,dict(pitch=80)))
        self.assertEqual([x[1:3] for x in result],[(0,1),(1,5)])

    def test_missing_ends_do_not_invent_boxes(self):
        for pos,edge in [(0,2),(2,0)]:
            p,data=fixture()
            del p["layout"]["detail"]["raw_regions"][0]["column_boxes_deskew"][pos]
            a=derive(p,p["blocks"],2,data)
            # The search band is narrower than one guarded pitch. Only
            # existing geometry may be retained, never evidence for the lost edge.
            self.assertEqual(sum(c["original_quad"] is not None for c in a["columns"]),2)
            q=locate(a,p["blocks"],page_id="test",block_ref="test:b",
                     block_raw_range=[edge*7,edge*7+6])
            self.assertEqual(q["location_level"],"half")
            self.assertEqual(q["evidence_boxes"],[{"bbox":p["blocks"][0]["bbox"],"location_level":"half"}])


if __name__ == "__main__":
    unittest.main()
