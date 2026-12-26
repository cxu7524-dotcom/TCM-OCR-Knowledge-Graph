"""Single-user console entry, always bound to the loopback interface."""
from __future__ import annotations

import os
import threading
import time
import webbrowser


def _user_setting(name):
    value = os.environ.get(name, "").strip()
    if value or os.name != "nt":
        return value
    # Explorer / terminals started before a user environment change can be stale.
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as env:
            value, kind = winreg.QueryValueEx(env, name)
        return value.strip() if kind == winreg.REG_SZ else ""
    except OSError:
        return ""


def configure():
    from app import semantic_auth as auth
    for name in ("TCM_SEMANTIC_LIVE", "TCM_SEMANTIC_CACHE"):
        if value := _user_setting(name):
            os.environ[name] = value
    os.environ.setdefault("TCM_SEMANTIC_LIVE", "1")
    if os.environ["TCM_SEMANTIC_LIVE"] == "1":
        # Keep the Windows fallback private to semantic inference, not ordinary QA.
        key = _user_setting("TCM_SEMANTIC_KEY") or _user_setting("TCM_LLM_API_KEY")
        auth._workstation_key = key


def serve(app, port):
    import uvicorn
    from app import semantic_auth as auth
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
                                          proxy_headers=False, access_log=False))
    print("全书知识库 · DeepSeek ·", {"ready":"按书确认后在线分析", "offline":"仅离线复用",
                                  "missing_key":"在线服务未配置"}[auth.cloud_status()], flush=True)

    def open_after_bind():
        while not server.started:
            if server.should_exit:
                return
            time.sleep(.1)
        if os.getenv("TCM_NO_BROWSER") != "1":
            webbrowser.open(f"http://127.0.0.1:{port}/")

    threading.Thread(target=open_after_bind, daemon=True).start()
    server.run()
