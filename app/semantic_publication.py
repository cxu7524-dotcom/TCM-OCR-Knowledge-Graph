"""Project only current, independently approved facts for tables, graph, export and QA."""
from __future__ import annotations

from app import semantic_auth as auth
from app.semantic_db import current, database
from app.semantic_facts import dose_parts
from app.semantic_jobs import live_version, materialize, projection_version
from app.semantic_review import Review
from app.semantic_source import snapshot, SourceError
from graph.approved_book import build_approved


def _formulas(review):
    audit = {e["review_id"]:e for e in review.events}
    facts = review.facts

    def field(k):
        f = facts[k]
        if not (f["text_verified"] and f["semantic_verified"] and f["publish_approved"]
                and f["evidence"] and not f["blocked"] and f["decision"] == "pending"):
            return None
        if any(not facts[d]["publish_approved"] for d in f["dependencies"]):
            return None
        approved = audit[f["approval"]]
        ids = [f["text_review"],f["relation_review"],f["approval"]]
        if any(audit[r]["subject"] != k or audit[r]["action"] != op
               for r,op in zip(ids,("text","semantic","publish"),strict=True)):
            raise SourceError("审批来源不一致，已停止发布。")
        meta = {n:approved[n] for n in ("operator","source","review_id","time","source_version","dependency_version")}
        ev = [dict(p,book_id=review.job["book_id"],subject=k,field=f["label"],
                   approval_id=f["approval"],status="已批准发布") for p in f["evidence"]]
        result = dict(id=k,label=f["label"],value=f["value"],evidence=ev,review_ids=ids,
                      status="已批准发布",approval=meta,approval_id=f["approval"],manual=f["manual"],
                      dependencies=[facts[d]["approval"] for d in f["dependencies"]])
        if f["kind"] in ("dose","shared"):
            result.update(dose_parts(f["value"], compiler_version=review.view.get("compiler_version","1.0")))
        if f["kind"] == "shared":
            result.update(group_id=k,members=f["members"],marker=f["marker"])
            if f.get("ocr_marker"):
                result["ocr_marker"] = f["ocr_marker"]
        return result

    result = []
    for f in review.formulas:
        title = field(f["title"])
        if not title:
            continue
        rows = []
        for r in f["rows"]:
            keys = r["fields"]
            owner = field(keys["owner"])
            if not owner:
                continue
            variant = facts[keys["owner"]]["variant"]
            # A raw qualifier excludes base composition. It authorizes no claim
            # of its own: each modifier needs its own approved, cited edge.
            row = dict(occurrence_id=r["id"],herb=owner,relation="药味归属" if variant else "组成")
            for key in ("dose","processing","condition","operation"):
                if key in keys and (value := field(keys[key])):
                    if "members" not in value or r["id"] in value["members"]:
                        row[key] = value
            rows.append(row)
        result.append(dict(entry_id=f["id"],name=title["value"],title=title,rows=rows,
                           attributes=[v for k in f["attributes"] if (v := field(k))],
                           scope="仅列已批准项目，不代表完整处方。"))
    return result


def publication(book_id):
    test = auth.configured().test
    with database() as conn:
        snap = snapshot(conn, book_id)
        job = current(conn, book_id)
        valid = job and job["stamp"] == snap["stamp"] and job["test_only"] == test
        rows = conn.execute("SELECT * FROM semantic_events WHERE job_id=? ORDER BY seq",
                            (job["job_id"],)).fetchall() if valid else []
    formulas = []
    if valid and job["revision"]:
        payload, view = materialize(job)
        review = Review(job,payload,view,rows)
        review.validate_regions()
        formulas = _formulas(review)
    graph, triples = build_approved(formulas, book_id, test_only=test)
    version = projection_version(snap,job,test)
    # OCR can change in a second tab during the expensive verification replay.
    # Recheck immediately before returning any positive answer, graph or table.
    if formulas and live_version(book_id)["version"] != version:
        raise SourceError("审批或原文在读取期间已变化，请刷新。")
    return dict(book=dict(book_id=book_id,title=snap["title"]),source="approved",test_only=test,
                version=version,stale=bool(job and not valid),formulas=formulas,graph=graph,triples=triples)
