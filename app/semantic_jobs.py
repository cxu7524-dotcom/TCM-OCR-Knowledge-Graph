"""Idempotent whole-book jobs. No write transaction spans OCR alignment or inference."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import secrets
import subprocess
import sys

from fastapi import HTTPException

from app import store, semantic_auth as auth, semantic_worker as worker
from app.semantic_db import current, database, latest, now
from app.semantic_source import adapt, snapshot, SourceError
from extract.deepseek_primary import replay, workbench_view
from extract.semantic_card.layout import Layout
from extract.semantic_card.protocol import compact, fingerprint, parse

_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="semantic")
log = logging.getLogger(__name__)
_PUBLIC = ("job_id", "stamp", "configuration", "prompt", "live", "status", "started", "updated", "revision")

_CLOUD = {
    "offline": "当前处于离线模式，本书尚无完整可复用结果。请在启用在线分析的主工作台重试。",
    "missing_key": "当前未配置可用的 DeepSeek 服务。请联系本机维护者检查凭据后重启。",
    "ready": "本书需要在线分析，请确认同意发送当前版本的正文。",
}


def _problem(code):
    if code in {"timeout", "connection", "transport_error"}:
        cause = "模型服务连接超时" if code == "timeout" else "无法连接模型服务"
        return cause + "。请求计费状态待确认，请先核对服务记录，系统不会自动重发。"
    if code in {"authentication", "model_unavailable", "model_mismatch", "request_rejected", "redirect"}:
        return "模型服务未接受请求，请联系维护者检查凭据、额度和模型可用性。"
    if code in {"task_request_limit", "budget_limit", "root_call_limit"}:
        return "已达到请求上限。请联系维护者核对使用量。"
    if code in {"in_flight", "missing_or_corrupt_receipt", "ledger_mismatch", "orphan_receipt",
                "invalid_task_journal", "missing_task_journal"}:
        return "上次请求记录不完整。已停止重复发送，请联系维护者核对记录。"
    if code in {"rate_limit", "server_error"}:
        return "模型服务繁忙，请稍后核对请求记录并重试。"
    if code in {"oversize", "unsafe_payload"}:
        return "正文超出限制或含有不适合发送的内容，请检查后重试。"
    if code == "context_only":
        return "模型仅返回相邻内容，请核对未覆盖的正文。"
    return "模型返回的内容格式异常，请核对缺失的字段或页面。"


def summary(job):
    if not job:
        return None
    result = dict({k: job[k] for k in _PUBLIC}, **parse(job["info"]))
    if result["status"] == "failed" and "offline_cache_miss" in result.get("failures", []):
        result["message"] = "上次未启用在线分析。请重新生成，系统会先检查已有结果。"
    if result["status"] == "stale":
        result["message"] = "当前正文或页序已修改，请重新生成。"
    return result


def _expired(job):
    return (job and job["status"] == "running"
            and (datetime.now(timezone.utc)-datetime.fromisoformat(job["updated"])).total_seconds() > 300)


def _expire(conn, job):
    conn.execute("UPDATE semantic_jobs SET status='interrupted',updated=? "
                 "WHERE job_id=? AND status='running' AND updated=?", (now(), job["job_id"], job["updated"]))


def start(book_id, data, request):
    operator = auth.local_operator(request)
    test = operator.test
    if not data.whole_book or data.page_ids is not None:
        raise HTTPException(400, "DeepSeek 语义抽取请使用整书范围。")
    live = data.allow_cloud
    if live:
        if live is not True or data.public_text is not True:
            raise HTTPException(403, "请先确认本书正文的发送授权。")
        if not auth.live_enabled():
            raise HTTPException(403, _CLOUD[auth.cloud_status()])
    configuration = worker.configuration(data.prompt)
    with database(write=True) as conn:
        conn.execute("INSERT OR IGNORE INTO semantic_epochs VALUES(?,0)", (book_id,))
        snap = snapshot(conn, book_id)
        if data.source_stamp != snap["stamp"]:
            raise HTTPException(409, "正文或页序已变化，请刷新后再确认。")
        previous = latest(conn, book_id)
        if _expired(previous):
            _expire(conn, previous)
        elif previous and previous["status"] == "running":
            if previous["stamp"] != snap["stamp"] or previous["configuration"] != configuration:
                raise HTTPException(409, "本书已有其他版本的任务，结束后请重试。")
            return dict(job=summary(previous), reused="running")
        active = current(conn, book_id)
        if active and active["stamp"] == snap["stamp"]:
            if active["test_only"] != test:
                raise HTTPException(403, "请使用独立的测试数据库。")
            if active["status"] == "complete" and active["configuration"] == configuration:
                return dict(job=summary(active), reused="saved")
        # Consume the matching local check in this write transaction. A second
        # confirmation, another book, or an edited scan cannot reuse this grant.
        if live and (not previous or previous["status"] != "needs_consent"
                     or previous["stamp"] != snap["stamp"] or previous["test_only"] != test
                     or previous["configuration"] != configuration):
            raise HTTPException(409, "本书授权范围已变化，请重新生成并确认。")
        jid = secrets.token_hex(16)
        when = now()
        conn.execute("""INSERT INTO semantic_jobs(job_id,book_id,stamp,configuration,prompt,live,
                       test_only,status,started,updated) VALUES(?,?,?,?,?,?,?,'running',?,?)""",
                     (jid, book_id, snap["stamp"], configuration, data.prompt, live, test, when, when))
        job = dict(latest(conn, book_id))
        if live:
            job["consented_by"] = operator.name
    _pool.submit(_run, job)
    return dict(job=summary(job), reused=None)


def _step(job, info, *, final=None, payload=None):
    with database(write=True) as conn:
        record = conn.execute("SELECT status FROM semantic_jobs WHERE job_id=?", (job["job_id"],)).fetchone()
        if not record or record[0] != "running":
            return False
        bid = job["book_id"]
        if final and snapshot(conn, bid)["stamp"] != job["stamp"]:
            final, payload = "stale", None
        old = current(conn, bid)
        if payload and old and old["stamp"] == job["stamp"]:
            if (final == "partial" and old["status"] == "complete") or old["revision"]:
                info["kept_previous"] = True
        activate = bool(payload and not info.get("kept_previous"))
        if activate:
            conn.execute("UPDATE semantic_jobs SET active=0 WHERE book_id=?", (bid,))
        conn.execute("""UPDATE semantic_jobs SET info=?,updated=?,status=?,payload=?,digest=?,active=?
                     WHERE job_id=?""", (compact(info), now(), final or "running",
                                         compact(payload) if payload else None,
                                         fingerprint(payload) if payload else None, activate, job["job_id"]))
        return True


def _collect(job, item, info):
    cache = Path(os.getenv("TCM_SEMANTIC_CACHE") or store.PATHS.store_dir / "semantic_requests")
    env = os.environ.copy()
    for name in list(env):
        if name in {"TCM_SEMANTIC_KEY", "TCM_LLM_API_KEY"} or name.startswith("TCM_SEMANTIC_REVIEW"):
            env.pop(name)
    if job["live"]:
        if not auth.live_enabled():
            raise SourceError("服务端云端连接未启用。")
        env.update(TCM_LLM_API_KEY=auth.model_key(),
                   TCM_LLM_BACKEND="cloud", TCM_LLM_BASE_URL=worker.BASE, TCM_LLM_MODEL=worker.FLASH)
    limit = os.getenv("TCM_SEMANTIC_LIMIT", str(worker.LIMIT))
    if not limit.isdecimal() or not 1 <= int(limit) <= worker.LIMIT:
        raise SourceError("服务端请求上限无效，请联系维护者检查配置。")
    message = compact(dict(item=item, prompt=job["prompt"], configuration=job["configuration"], limit=int(limit),
                           cache=str(cache.resolve()), live=bool(job["live"]))).encode("utf8")
    result = None
    cmd = [sys.executable, "-B", "-X", "utf8", "-m", "app.semantic_worker"]
    with subprocess.Popen(cmd, cwd=Path(__file__).resolve().parents[1], env=env, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)) as proc:
        proc.stdin.write(message)
        proc.stdin.close()
        for line in proc.stdout:
            kind, value = parse(line)
            if kind == "progress":
                info["attempts"].append(value)
                if not _step(job, info):
                    raise SourceError("任务版本已经失效。")
            elif kind == "failure":
                info["failure"] = value
            elif kind == "complete":
                result = value
        if proc.wait() or not result:
            if info.get("failure") in {"invalid_task_journal", "missing_task_journal", "task_request_limit"}:
                raise SourceError(_problem(info["failure"]))
            raise SourceError("模型工作进程未完成，请检查本机服务配置及请求记录。")
    return result


def _run(job):
    info = dict(model=worker.FLASH, phase="reading", windows=0, attempts=[], pages=0)
    if job.get("consented_by"):
        info["consented_by"] = job["consented_by"]
    try:
        with database() as conn:
            snap = snapshot(conn, job["book_id"], include_pages=True)
        if snap["stamp"] != job["stamp"]:
            return _step(job, info, final="stale")
        info.update(pages=len(snap["pages"]))
        if not _step(job, info):
            return
        item = adapt(snap)
        layout = Layout(item)
        info.update(phase="collecting", leaves=len(layout.pages),
                    windows=len(list(layout.windows(worker.PLAN.max_chars, worker.PLAN.context_chars))))
        if not _step(job, info):
            return
        with database() as conn:
            changed = snapshot(conn, job["book_id"])["stamp"] != job["stamp"]
        if changed:
            return _step(job, info, final="stale")
        replies = _collect(job, item, info)
        good = sum(bool(v.get("usable")) for _, v in replies)
        info.update(usable=good, terminal=len(replies),
                    failures=[v.get("status") for _, v in replies if not v.get("usable")])
        if not job["live"] and "offline_cache_miss" in info["failures"]:
            cloud = auth.cloud_status()
            info.update(message=_CLOUD[cloud], phase="authorization")
            return _step(job, info, final="needs_consent" if cloud == "ready" else "blocked")
        if info["failures"]:
            info["message"] = ("部分正文未完成。" if good else "") + _problem(info["failures"][0])
        if not good:
            return _step(job, info, final="failed")
        info.update(phase="validating")
        if not _step(job, info):
            return
        evidence = replay(item, replies, stage="A6", compiler_version=worker.COMPILER_VERSION)
        info.update(phase="organizing")
        if not _step(job, info):
            return
        view = workbench_view(evidence)
        info.update(formulas=len(view["formulas"]), tickets=len(view["review_tickets"]))
        payload = dict(item=item, responses=replies, compiler_version=worker.COMPILER_VERSION, grounding_version=2,
                       review_digest=view["review_digest"],
                       source_version=view["source_version"], dependency_version=view["dependency_version"])
        complete = all(v.get("usable") and v.get("schema_ok") for _, v in replies)
        if not complete and not info["failures"]:
            info["message"] = "部分字段格式异常，已保留可定位内容，请到待复核中核对。"
        _step(job, info, final="complete" if complete else "partial", payload=payload)
    except Exception as exc:
        info["message"] = str(exc) if isinstance(exc, SourceError) else "无法生成候选，请检查输入及请求状态。"
        log.warning("semantic job %s failed (%s)", job["job_id"], type(exc).__name__)
        _step(job, info, final="failed")


def materialize(job):
    try:
        payload = parse(job["payload"])
        if fingerprint(payload) != job["digest"] or payload["item"]["book_id"] != job["book_id"]:
            raise SourceError("候选快照不完整，已阻止审批与发布。")
        if payload.get("grounding_version", 1) not in (1, 2):
            raise SourceError("未知的原文定位版本，请更新工作台。")
        view = workbench_view(replay(payload["item"], payload["responses"], stage="A6",
                                     compiler_version=payload.get("compiler_version", "1.0"),
                                     legacy_grounding=payload.get("grounding_version", 1) == 1))
        if any(view[k] != payload[k] for k in ("review_digest", "source_version", "dependency_version")):
            raise SourceError("候选校验版本已变化，请重新生成。")
        return payload, view
    except SourceError:
        raise
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        raise SourceError("无法核对候选，请检查版本或回执。") from exc


def projection_version(snap, job, test):
    valid = job and job["stamp"] == snap["stamp"] and job["test_only"] == test
    return fingerprint([snap["stamp"],job["job_id"] if valid else None,job["revision"] if valid else 0])


def live_version(book_id):
    with database() as conn:
        snap = snapshot(conn, book_id)
        version = projection_version(snap,current(conn,book_id),auth.configured().test)
    return dict(stamp=snap["stamp"],version=version)


def read_state(book_id, request, *, graph_summary=True):
    with database() as conn:
        snap = snapshot(conn, book_id)
        last = latest(conn, book_id)
        active = current(conn, book_id)
        events = conn.execute("SELECT * FROM semantic_events WHERE job_id=? ORDER BY seq",
                              (active["job_id"],)).fetchall() if active else []
    if _expired(last):
        with database(write=True) as conn:
            _expire(conn, last)
            last = latest(conn, book_id)
    is_test = auth.configured().test
    outdated = bool(active and (active["stamp"] != snap["stamp"] or active["test_only"] != is_test))
    state = dict(book_id=book_id, title=snap["title"], source_stamp=snap["stamp"], stale=outdated,
                 test_only=is_test, live_enabled=auth.live_enabled(), cloud_status=auth.cloud_status(),
                 page_count=len(snap["manifest"]),
                 last_job=summary(last), current=None,
                 version=projection_version(snap,active,is_test))
    if active and not outdated:
        payload, view = materialize(active)
        from app.semantic_review import project
        state["current"] = project(active, payload, view, events)
        state["current"]["job"] = summary(active)
        state["current"]["review_actions"] = ["confirm_review", "reopen_review"]
        state["current"]["dose_marker_review"] = True
        if graph_summary:
            from graph.semantic_book import build_semantic_graph
            state["current"]["graph_stats"] = build_semantic_graph(
                state["current"], book_id, test_only=is_test)["stats"]
        state["current"]["job"]["tickets"] = state["current"]["review_counts"]["pending"]
        if state["last_job"] and state["last_job"]["job_id"] == active["job_id"]:
            state["last_job"]["tickets"] = state["current"]["job"]["tickets"]
    return state
