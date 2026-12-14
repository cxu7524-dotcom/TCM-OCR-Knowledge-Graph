# -*- coding: utf-8 -*-
"""
qa/llm_client.py —— 问答大模型调用客户端（兼容本机 Ollama/vLLM 与云端 OpenAI 兼容接口）

支持三类后端（由 CONFIG.llm.backend 决定）：
  - cloud  ：HTTPS OpenAI 兼容 /chat/completions，使用环境变量 TCM_LLM_API_KEY Bearer 鉴权；
  - vllm   ：本机 OpenAI 兼容 /chat/completions（受 is_local() 约束）；
  - ollama ：本机 Ollama /api/chat（受 is_local() 约束）。

调用失败一律返回 None，由上层（qa/rag.py / qa/generate.py）降级为原文摘录或保守拒答，
绝不因为模型不可用而伪造输出，也绝不在日志中泄露密钥。
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from typing import List, Optional

from app.config import CONFIG
from app.schemas import Evidence

logger = logging.getLogger("tcm.llm")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _is_cloud() -> bool:
    return (CONFIG.llm.backend or "").strip().lower() == "cloud"


def _is_openai_compat() -> bool:
    return (CONFIG.llm.backend or "").strip().lower() in {"cloud", "vllm"}


def _chat_endpoint() -> str:
    """按后端类型构造对话接口地址。"""
    base = (CONFIG.llm.base_url or "").rstrip("/")
    if _is_openai_compat():
        if base.endswith("/chat/completions"):
            return base
        return base + "/chat/completions"
    if base.endswith("/v1"):
        return base[:-3] + "/api/chat"
    return base + "/api/chat"


def _system_prompt() -> str:
    return (
        "你是一名中医古籍文献辅助检索助手。你只能依据用户提供的【原文证据】来回答，"
        "不得编造、不得补充证据之外的信息，不得给出任何诊断、用药、疗效或剂量建议。"
        "回答要简洁、忠于原文，并在关键结论后用【出处】标注对应的证据编号。"
        "如果证据不足以回答，就如实说『依据不足』，不要猜测。"
    )


def _build_user_prompt(query: str, evidences: List[Evidence]) -> str:
    lines = [f"问题：{query}", "", "以下是可用的原文证据："]
    for i, e in enumerate(evidences, start=1):
        loc = f"{e.page_id} / {e.line_id}"
        lines.append(f"[{i}] 原文：{e.quote}（出处：{loc}）")
    lines.append("")
    lines.append("请仅依据以上证据回答上面的问题。")
    return "\n".join(lines)


def _extract_openai_text(body: dict) -> str:
    choices = body.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    if not isinstance(msg, dict):
        return ""
    content = msg.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts).strip()
    return ""


def _post_json(url: str, payload: dict, headers: dict, timeout: float, *, cloud: bool) -> Optional[dict]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers=headers)
    opener = urllib.request.build_opener(_NoRedirect()).open if cloud else urllib.request.urlopen
    with opener(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat_messages(messages: List[dict],
                  temperature: Optional[float] = None,
                  max_tokens: Optional[int] = None,
                  timeout: Optional[float] = None) -> Optional[str]:
    """通用对话入口：接收 OpenAI 风格 messages，供 RAG 与外部文献补充使用。

    失败（超时 / 连接失败 / 模型缺失 / 返回空）一律返回 None，由上层安全降级。
    """
    if not llm_available() or not messages:
        return None

    temp = float(CONFIG.llm.temperature if temperature is None else temperature)
    tokens = int(CONFIG.llm.max_tokens if max_tokens is None else max_tokens)
    req_timeout = float(CONFIG.llm.timeout if timeout is None else timeout)
    cloud = _is_cloud()

    if _is_openai_compat():
        headers = {"Content-Type": "application/json"}
        if cloud:
            key = os.environ.get("TCM_LLM_API_KEY", "").strip()
            if not key:
                return None
            headers["Authorization"] = "Bearer " + key
        payload: dict = {
            "model": CONFIG.llm.model,
            "stream": False,
            "messages": messages,
            "temperature": temp,
            "max_tokens": tokens,
        }
        thinking = (CONFIG.llm.thinking or "").strip().lower()
        if cloud and thinking in {"enabled", "disabled"}:
            payload["thinking"] = {"type": thinking}
        elif cloud and not thinking:
            # 问答链路优先响应速度；若服务端不支持 thinking 参数，下方会兼容重试
            payload["thinking"] = {"type": "disabled"}

        url = _chat_endpoint()
        try:
            body = _post_json(url, payload, headers, req_timeout, cloud=cloud)
        except Exception as exc:
            if "thinking" in payload and not thinking:
                payload.pop("thinking", None)
                try:
                    body = _post_json(url, payload, headers, req_timeout, cloud=cloud)
                except Exception as retry_exc:
                    logger.warning("问答 LLM 调用失败（%s）：%s", CONFIG.llm.backend, type(retry_exc).__name__)
                    return None
            else:
                logger.warning("问答 LLM 调用失败（%s）：%s", CONFIG.llm.backend, type(exc).__name__)
                return None
        text = _extract_openai_text(body or {})
        return text or None

    # 本机 Ollama /api/chat
    payload = {
        "model": CONFIG.llm.model,
        "stream": False,
        "messages": messages,
        "options": {
            "temperature": temp,
            "num_predict": tokens,
        },
    }
    try:
        body = _post_json(_chat_endpoint(), payload, {"Content-Type": "application/json"}, req_timeout, cloud=False)
    except Exception as exc:
        logger.warning("本机 LLM 调用失败：%s", type(exc).__name__)
        return None
    text = ((body or {}).get("message") or {}).get("content") or ""
    return text.strip() or None


def chat(query: str, evidences: List[Evidence]) -> Optional[str]:
    """根据证据生成简短回答；失败返回 None。"""
    if not llm_available() or not (evidences or []):
        return None
    messages = [
        {"role": "system", "content": _system_prompt()},
        {"role": "user", "content": _build_user_prompt(query, evidences)},
    ]
    return chat_messages(messages)


def llm_available() -> bool:
    """轻量探活：依据 CONFIG.llm.enabled 判断本机或云端模型配置是否就绪。"""
    return bool(CONFIG.llm.enabled)
