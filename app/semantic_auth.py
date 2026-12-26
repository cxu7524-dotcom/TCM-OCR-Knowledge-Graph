"""Loopback access, audit labels and semantic model settings for the workstation."""
from __future__ import annotations

from dataclasses import dataclass
import os
from urllib.parse import urlsplit

from fastapi import HTTPException

_workstation_key = ""


@dataclass(frozen=True)
class Operator:
    name: str
    test: bool

    @property
    def source(self):
        return "isolated_test" if self.test else "local_reviewer"


def configured():
    from app import store
    from app.config import PathConfig
    test = os.getenv("TCM_SEMANTIC_TEST") == "1"
    if test and store.PATHS.db_path.resolve() == PathConfig().db_path.resolve():
        raise HTTPException(403, "测试审核必须使用独立数据目录。")
    # Preserve the audit format without collecting or claiming a person's identity.
    return Operator("隔离测试" if test else "本机操作", test)


def model_key():
    return _workstation_key or os.getenv("TCM_SEMANTIC_KEY", "").strip() or os.getenv("TCM_LLM_API_KEY", "").strip()


def cloud_status():
    if os.getenv("TCM_SEMANTIC_LIVE") != "1":
        return "offline"
    return "ready" if model_key() else "missing_key"


def live_enabled():
    return cloud_status() == "ready"


def local_operator(request):
    if not local(request, write=True):
        raise HTTPException(403, "仅限本机工作台。")
    return configured()


def local(request, *, write=False):
    if not request or not request.client or request.client.host not in {"127.0.0.1", "::1"}:
        return False
    if any(k == "forwarded" or k.startswith("x-forwarded-") or k == "x-real-ip" for k in request.headers):
        return False
    host = request.headers.get("host", "")
    try:
        parts = urlsplit("//" + host)
        if (parts.hostname not in {"127.0.0.1", "::1", "localhost"} or parts.username or parts.password
                or parts.path or parts.query or parts.fragment):
            return False
        if request.scope.get("server") and (parts.port or (443 if request.url.scheme == "https" else 80)
                                             ) != request.scope["server"][1]:
            return False
    except ValueError:
        return False
    if write and (request.headers.get("origin") != request.url.scheme + "://" + host
                  or request.headers.get("x-workbench-action") != "semantic"
                  or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"):
        return False
    return True
