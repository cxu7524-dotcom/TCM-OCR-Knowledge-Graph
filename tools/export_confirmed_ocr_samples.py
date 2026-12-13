"""Build a training manifest from explicitly human-confirmed OCR crop labels.

Inputs are trusted human review exports, not raw OCR output. Offsets are in
source image pixels; unknown offsets must not be passed as character labels.
The exporter writes a separate manifest, never edits source reviews.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

_TYPES = {"single_char","short_text","herb","dual_track","difficult","control"}


def _digest(value):
    return isinstance(value,str) and len(value)==64 and all(c in "0123456789abcdef" for c in value)


def build_manifest(rows):
    samples = []
    keys = {}
    image_books = {}
    rejected = collections.Counter()
    for row in rows:
        if not isinstance(row,dict) or row.get("human_confirmed") is not True:
            rejected["not_human_confirmed"] += 1
            continue
        book, page, label, version = (row.get(k) for k in ("book_id","page_id","corrected_text","version_id"))
        image, bbox = row.get("image_sha256"),row.get("bbox")
        typ = row.get("sample_type")
        image_ref = row.get("image_reference")
        if not all(isinstance(x,str) and x.strip() for x in (book,page,label,version,image_ref)):
            rejected["missing_provenance"] += 1
            continue
        if not _digest(image) or not isinstance(bbox,list) or len(bbox)!=4 or not all(type(x) is int for x in bbox) or not (0<=bbox[0]<bbox[2] and 0<=bbox[1]<bbox[3]):
            rejected["invalid_geometry_or_hash"] += 1
            continue
        if typ not in _TYPES or typ=="single_char" and (len(label)!=1 or row.get("character_bbox_confirmed") is not True):
            rejected["invalid_sample_type_or_character_alignment"] += 1
            continue
        key=(image,*bbox)
        if key in keys:
            if keys[key]!=label:
                raise ValueError("Conflicting human labels for the same image crop")
            rejected["duplicate"] += 1
            continue
        if image in image_books and image_books[image]!=book:
            raise ValueError("Same scan assigned to multiple books; resolve before exporting")
        image_books[image]=book
        keys[key]=label
        bucket=int(hashlib.sha256(book.encode("utf-8")).hexdigest()[:8],16)%100
        samples.append({k:row[k] for k in (
            "book_id","page_id","version_id","image_sha256","image_reference",
            "bbox","corrected_text","sample_type","human_confirmed","character_bbox_confirmed",
            "error_type","model_version","pipeline_version","confirmation_source") if k in row}
            | {"split":"train" if bucket<80 else "validation" if bucket<90 else "test"})
    return {"schema":1,"split_unit":"book_id","samples":samples,"rejected":dict(rejected)}


def same_edition_glyphs(manifest, book_id, version_id, character):
    """Return only verified aligned glyph samples; no matches means no evidence."""
    return [s for s in manifest["samples"] if s["book_id"]==book_id and
            s["version_id"]==version_id and s["sample_type"]=="single_char" and
            s["corrected_text"]==character]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("confirmed_jsonl",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    with args.confirmed_jsonl.open(encoding="utf-8-sig") as stream:
        result=build_manifest(json.loads(line) for line in stream if line.strip())
    with args.output.open("x",encoding="utf-8") as stream:
        json.dump(result,stream,ensure_ascii=False,indent=2)


if __name__=="__main__":
    main()
