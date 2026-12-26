from typing import Literal

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field

from app import semantic_auth as auth, semantic_jobs as jobs
from app.semantic_source import SourceError

router = APIRouter()


@router.get("/api/books/{book_id}/semantic")
def semantic_state(book_id: str, request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return jobs.read_state(book_id, request)
    except SourceError as exc:
        raise HTTPException(409, str(exc)) from exc


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    page_id: str
    block_ref: str
    start: int
    end: int
    quote: str = Field(min_length=1, max_length=240)


@router.get("/api/books/{book_id}/semantic/graph")
def semantic_graph(book_id: str, response: Response,
                   mode: Literal["occurrence", "canonical"] = "occurrence",
                   visibility: Literal["all", "verified", "clear"] = "all"):
    from fastapi.responses import JSONResponse
    from app.semantic_graph import current_graph, GraphVersionChanged
    response.headers["Cache-Control"] = "no-store"
    try:
        return current_graph(book_id, mode=mode, visibility=visibility)
    except GraphVersionChanged as exc:
        return JSONResponse(status_code=409, headers={"Cache-Control":"no-store"},
                            content={"code":"semantic_version_changed","detail":str(exc)})
    except SourceError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/api/books/{book_id}/semantic/version")
def semantic_version(book_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return jobs.live_version(book_id)
    except SourceError as exc:
        raise HTTPException(404, str(exc)) from exc


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    job_id: str
    request_id: str = Field(pattern=r"^[a-zA-Z0-9_.-]{8,96}$")
    revision: int = Field(ge=0)
    subject: str = Field(min_length=1, max_length=180)
    action: Literal["text","semantic","publish","revoke","reject","defer","correct","scope",
                    "confirm_group","confirm_formula_groups","reset_image","confirm_field","confirm_formula",
                    "add_row","add_processing","add_attribute","delete_row","restore","canonical",
                    "confirm_review","reopen_review"]
    ticket_id: str = Field(default="", max_length=220)
    source_version: str
    dependency_version: str
    members: list[str] = Field(default_factory=list, max_length=256)
    note: str = Field(default="", max_length=500)
    edit: Edit | None = None
    canonical: str = Field(default="", max_length=48)
    label: str = Field(default="", max_length=12)
    also_publish: bool = False


@router.post("/api/books/{book_id}/semantic/review")
def review(book_id: str, payload: Decision, request: Request):
    from app.semantic_review import decide
    operator = auth.local_operator(request)
    try:
        return decide(book_id, payload, operator)
    except SourceError as exc:
        raise HTTPException(409, str(exc)) from exc


@router.get("/api/books/{book_id}/approved")
def approved(book_id: str, response: Response):
    from app.semantic_publication import publication
    response.headers["Cache-Control"] = "no-store"
    try:
        return publication(book_id)
    except SourceError as exc:
        raise HTTPException(409, str(exc)) from exc


def approved_only(payload):
    return (any(str(payload.get(k, "")).strip().lower() == "approved" for k in ("scope", "mode"))
            or str(payload.get("approved_only", "")).strip().lower() in {"true", "1"})


def approved_qa(payload):
    from app.semantic_publication import publication
    from qa.approved import answer, EMPTY
    bid = payload.get("book_id")
    if not isinstance(bid, str) or not bid:
        raise HTTPException(400, "已审核知识问答需指定一本书。")
    try:
        data = publication(bid)
    except SourceError:
        return dict(answer=EMPTY,answered=False,evidence=[],source="approved",scope="approved")
    return answer(payload.get("question") or payload.get("q"),data)


@router.get("/api/books/{book_id}/approved/version")
def approved_version(book_id: str, response: Response):
    response.headers["Cache-Control"] = "no-store"
    try:
        return jobs.live_version(book_id)
    except SourceError as exc:
        raise HTTPException(404, str(exc)) from exc
