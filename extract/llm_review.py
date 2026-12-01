"""Full-page review protocol; this module never changes rule extraction results.

Evidence is a list of {block_ref, quote} with optional integer start, where quote must be verbatim from
that block. Parsing checks shape only: the future merge must corroborate every
quote and enforce evidence per row, including rejecting unsupported rejections.
IDs in id_to_original_index index the respective input sequences (zero-based).
A successful review returns output; on any error output is None and callers must
retain the original rule results. Diagnostics contain only bounded metadata.
"""
from __future__ import annotations

from dataclasses import asdict, is_dataclass, replace
import json
import os
import re

from app.schemas import ENTITY_TYPES
from extract.llm_extraction import build_input
from extract.llm_local import LocalLLMExtractor
from extract.schema import RELATIONS

REVIEW_PROMPT_VERSION = "tcm-review-prompt-1.0"
REVIEW_PROTOCOL_VERSION = "tcm-review-protocol-1.0"
REVIEW_SYSTEM_PROMPT = """你是中医古籍 OCR 规则抽取的全文复核员。按阅读顺序通读全页，结合条目边界、组成、注释、否定和条件判断，严禁使用外部知识补写。
任务一：复核已有规则实体(RE)与关系(RR)，剔除非药/非方误识别、主体归属错误、制备过程误作方名等。注意：rule_entity_reviews 和 rule_relation_reviews 仅输出 verdict 为 "reject" 或 "uncertain" 的项，确认正确的 "keep" 项一律省略（仅当某实体被 reject 但某关联关系需保留时输出 keep）。
任务二：补充遗漏实体(missing_entities)和遗漏关系(missing_relations)，检查 rule_skipped 中可恢复信息；已有实体复用 RE ID，新实体用 ME-001 等不冲突唯一 ID，name 尽量直接沿用原文用字。
关系约束：允许实体类型=["药材","方剂","剂量","主治","功效","性味","归经","禁忌"]，允许关系类型=["组成","剂量","主治","功效","性味","归经","禁忌","别名"]；非"剂量"关系且主体为方剂/药材时，entry_anchor_id 必须等于 subject_id；"组成"的 entry_anchor_id 必须等于 subject_id。
证据约束：每项判断与补充提供真实 block_ref 及该块中严格逐字照录的最小原文短句 quote（不要反复粘贴整行），重复短句加从零开始的字符位置 start。归属不明或残缺放 unresolved。
仅返回五数组 JSON 对象：
{"rule_entity_reviews":[{"rule_id":"RE-001","verdict":"reject|uncertain|keep","reason":"","evidence":[{"block_ref":"","quote":""}]}],"rule_relation_reviews":[...],"missing_entities":[{"id":"ME-001","name":"","type":"","evidence":[{"block_ref":"","quote":""}]}],"missing_relations":[{"subject_id":"","object_id":"","type":"","entry_anchor_id":"","subject_evidence":[{"block_ref":"","quote":""}],"relation_evidence":[{"block_ref":"","quote":""}],"qualifier":""}],"unresolved":[{"evidence":[{"block_ref":"","quote":""}],"reason":"","candidate_subject_ids":[]}]}"""


def _object(properties):
    return {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": False}


_text = {"type": "string"}
_nonempty = {"type": "string", "minLength": 1}
_evidence_item = {"anyOf": [
    _object({"block_ref": _nonempty, "quote": _nonempty}),
    _object({"block_ref": _nonempty, "quote": _nonempty, "start": {"type": "integer", "minimum": 0}}),
]}
_evidence = {"type": "array", "items": _evidence_item}
_candidate_evidence = {**_evidence, "minItems": 1}
_review = _object({"rule_id": _nonempty, "verdict": {"type": "string", "enum": ["keep", "reject", "uncertain"]},
                   "reason": _text, "evidence": _evidence})
REVIEW_OUTPUT_SCHEMA = _object({
    "rule_entity_reviews": {"type": "array", "items": _review},
    "rule_relation_reviews": {"type": "array", "items": _review},
    "missing_entities": {"type": "array", "items": _object({"id": _nonempty, "name": _nonempty,
        "type": {"type": "string", "enum": list(ENTITY_TYPES)}, "evidence": _candidate_evidence})},
    "missing_relations": {"type": "array", "items": _object({"subject_id": _nonempty, "object_id": _nonempty,
        "type": {"type": "string", "enum": list(RELATIONS)}, "entry_anchor_id": _nonempty,
        "subject_evidence": _candidate_evidence, "relation_evidence": _candidate_evidence, "qualifier": _text})},
    "unresolved": {"type": "array", "items": _object({"evidence": _candidate_evidence, "reason": _text,
        "candidate_subject_ids": {"type": "array", "items": _nonempty}})},
})


def _record(item):
    if is_dataclass(item) and not isinstance(item, type):
        return asdict(item)
    if isinstance(item, dict):
        return dict(item)
    raise ValueError("invalid rule record")


def build_review_input(blocks, rule_entities, rule_triples, rule_skipped=(), target_refs=None):
    """Build JSON-serializable full-page input and maps to original sequence indices."""
    payload = build_input(blocks, target_refs)
    payload.update(prompt_version=REVIEW_PROMPT_VERSION, protocol_version=REVIEW_PROTOCOL_VERSION,
                   protocol=REVIEW_OUTPUT_SCHEMA)
    positions = {b["block_ref"]: i for i, b in enumerate(payload["blocks"])}
    line_positions = {b["line_id"]: i for i, b in enumerate(payload["blocks"])}

    def rows(items, prefix, fields):
        records = [_record(item) for item in items]
        def sort_key(pair):
            index, item = pair
            ref = item.get("block_ref") or (item.get("evidence_refs") or [""])[0]
            position = positions.get(ref, line_positions.get(item.get("line_id"), len(positions)))
            return (position, *(str(item.get(k) or "") for k in fields), index)
        result, mapping = [], {}
        for number, (index, item) in enumerate(sorted(enumerate(records), key=sort_key), 1):
            ident = f"{prefix}-{number:03d}"
            ref = item.get("block_ref") or (item.get("evidence_refs") or [""])[0]
            if not ref and item.get("line_id") in line_positions:
                ref = payload["blocks"][line_positions[item["line_id"]]]["block_ref"]
            row = {key: item[key] for key in fields if key in item}
            row.update(rule_id=ident, block_ref=ref)
            result.append(row)
            mapping[ident] = index
        return result, mapping

    payload["rule_entities"], entity_map = rows(rule_entities, "RE", ("type", "name", "line_id", "quote"))
    payload["rule_relations"], relation_map = rows(rule_triples, "RR", ("head", "relation", "tail", "line_id", "quote", "subject_rule"))
    payload["rule_skipped"] = [(_record(item) if isinstance(item, dict) or is_dataclass(item) else item) for item in rule_skipped]
    payload["id_to_original_index"] = {"entities": entity_map, "relations": relation_map}
    return payload


def _check(value, schema):
    if "anyOf" in schema:
        for option in schema["anyOf"]:
            try:
                _check(value, option)
                return
            except ValueError:
                pass
        raise ValueError("invalid alternative")
    kind = schema["type"]
    if kind == "object":
        if (not isinstance(value, dict) or not set(schema["required"]).issubset(value)
                or not set(value).issubset(schema["properties"])):
            raise ValueError("invalid fields")
        for key, sub in schema["properties"].items():
            if key in value:
                _check(value[key], sub)
    elif kind == "array":
        if not isinstance(value, list):
            raise ValueError("invalid array")
        for item in value:
            _check(item, schema["items"])
    elif kind == "integer":
        if type(value) is not int or value < schema.get("minimum", 0):
            raise ValueError("invalid integer")
    elif not isinstance(value, str) or len(value) < schema.get("minLength", 0) or ("enum" in schema and value not in schema["enum"]):
        raise ValueError("invalid string")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate field")
        result[key] = value
    return result


def parse_review_output(content, valid_rule_entity_ids, valid_rule_relation_ids):
    """Validate protocol and ID references; evidence authenticity is a merge responsibility."""
    if not isinstance(content, str):
        raise ValueError("invalid content")
    fence = re.fullmatch(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```\s*", content, re.DOTALL | re.IGNORECASE)
    data = json.loads(fence.group(1) if fence else content, object_pairs_hook=_unique_object)
    _check(data, REVIEW_OUTPUT_SCHEMA)
    entities, relations = set(valid_rule_entity_ids), set(valid_rule_relation_ids)
    if entities & relations:
        raise ValueError("colliding rule IDs")
    for key, valid in (("rule_entity_reviews", entities), ("rule_relation_reviews", relations)):
        ids = [row["rule_id"] for row in data[key]]
        if len(ids) != len(set(ids)) or not set(ids).issubset(valid):
            raise ValueError("invalid review IDs")
    new_ids = [row["id"] for row in data["missing_entities"]]
    if len(new_ids) != len(set(new_ids)) or set(new_ids) & (entities | relations):
        raise ValueError("invalid entity IDs")
    valid = entities | set(new_ids)
    for row in data["missing_relations"]:
        if any(row[key] not in valid for key in ("subject_id", "object_id", "entry_anchor_id")):
            raise ValueError("unknown entity reference")
    for row in data["unresolved"]:
        if not set(row["candidate_subject_ids"]).issubset(valid):
            raise ValueError("unknown candidate reference")
    return data


def _compact_wire_payload(payload):
    """Build a compact user-message JSON payload (~80% fewer tokens) without changing external contracts."""
    text_by_ref = {b["block_ref"]: b["text"] for b in payload.get("blocks", [])}
    blocks = []
    for b in payload.get("blocks", []):
        row = {"block_ref": b["block_ref"], "line_id": b["line_id"], "text": b["text"]}
        if b.get("layout_role") and b["layout_role"] != "text":
            row["layout_role"] = b["layout_role"]
        if b.get("scope") and b["scope"] != "target":
            row["scope"] = b["scope"]
        blocks.append(row)
    rule_entities = []
    for e in payload.get("rule_entities", []):
        row = {"rule_id": e["rule_id"], "type": e.get("type", ""), "name": e.get("name", ""), "block_ref": e.get("block_ref", "")}
        if e.get("quote") and e["quote"] != text_by_ref.get(e.get("block_ref", "")):
            row["quote"] = e["quote"]
        rule_entities.append(row)
    rule_relations = []
    for r in payload.get("rule_relations", []):
        row = {"rule_id": r["rule_id"], "head": r.get("head", ""), "relation": r.get("relation", ""),
               "tail": r.get("tail", ""), "block_ref": r.get("block_ref", "")}
        if r.get("subject_rule"):
            row["subject_rule"] = r["subject_rule"]
        if r.get("quote") and r["quote"] != text_by_ref.get(r.get("block_ref", "")):
            row["quote"] = r["quote"]
        rule_relations.append(row)
    rule_skipped = []
    for s in payload.get("rule_skipped", []):
        if isinstance(s, dict):
            rule_skipped.append({k: s[k] for k in ("line_id", "relation", "tail", "reason") if s.get(k)})
        else:
            rule_skipped.append(s)
    scopes = payload.get("entry_scopes") or {}
    entries = []
    for ent in scopes.get("entries") or []:
        refs = [src["block_ref"] for src in (ent.get("sources") or []) if isinstance(src, dict) and src.get("block_ref")]
        entries.append({"text": ent.get("text", ""), "block_refs": list(dict.fromkeys(refs))})
    wire = {
        "page_id": payload.get("page_id", ""),
        "target_block_refs": payload.get("target_block_refs", []),
        "blocks": blocks,
        "rule_entities": rule_entities,
        "rule_relations": rule_relations,
    }
    if entries:
        wire["entry_hints"] = entries
    if scopes.get("continuation"):
        wire["has_continuation"] = True
    if rule_skipped:
        wire["rule_skipped"] = rule_skipped
    return wire


def review_candidates(blocks, rule_entities, rule_triples, rule_skipped=(), target_refs=None, client=None):
    """Return output or a sanitized error; failures require fallback to rule results.

    id_to_original_index maps review IDs to positions in the caller's inputs.
    No raw response or exception text is retained. Quotes are unverified here.
    """
    result = {"output": None, "error": "", "model": None, "prompt_version": REVIEW_PROMPT_VERSION,
              "protocol_version": REVIEW_PROTOCOL_VERSION, "diagnostics": {},
              "id_to_original_index": {"entities": {}, "relations": {}}, "target_block_refs": []}
    try:
        payload = build_review_input(blocks, rule_entities, rule_triples, rule_skipped, target_refs)
        result["id_to_original_index"] = payload["id_to_original_index"]
        result["target_block_refs"] = payload["target_block_refs"]
    except Exception:
        result["error"] = "invalid_input"
        return result
    try:
        if client is None:
            client = LocalLLMExtractor()
            cfg = client.cfg
            cloud = cfg.backend.lower() == "cloud"
            thinking = cfg.thinking if cfg.thinking else (cfg.review_thinking if cloud else "")
            timeout = min(cfg.timeout, cfg.review_timeout) if cfg.review_timeout > 0 else cfg.timeout
            max_tokens = max(cfg.max_tokens, cfg.review_max_tokens) if cfg.review_max_tokens > 0 else cfg.max_tokens
            client.cfg = replace(cfg, thinking=thinking, timeout=timeout, max_tokens=max_tokens)
            client._retry_on_timeout = False
    except Exception:
        result["error"] = "client_error"
        return result
    try:
        wire_payload = _compact_wire_payload(payload)
        response = client.chat_result([{"role": "system", "content": REVIEW_SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(wire_payload, ensure_ascii=False, separators=(",", ":"))}], REVIEW_OUTPUT_SCHEMA)
        for key in ("status", "attempts", "completion_tokens", "reasoning_tokens", "content_length"):
            value = getattr(response, key, None)
            if type(value) is int and 0 <= value <= 100000000:
                result["diagnostics"][key] = value
        reason = getattr(response, "finish_reason", None)
        if reason in ("stop", "length", "content_filter", "tool_calls", "insufficient_system_resource"):
            result["diagnostics"]["finish_reason"] = reason
        model = getattr(response, "response_model", None)
        secret = os.environ.get("TCM_LLM_API_KEY", "")
        if isinstance(model, str) and re.fullmatch(r"[\w.\-/:]{1,256}", model) and not (secret and secret in model):
            result["model"] = model
        error = getattr(response, "error", "")
        if error:
            allowed = {"configuration", "authentication", "model_unavailable", "rate_limit", "server_error", "http_error", "timeout", "connection_error", "invalid_response", "truncated"}
            result["error"] = error if error in allowed else "client_error"
        else:
            result["output"] = parse_review_output(response.content, payload["id_to_original_index"]["entities"], payload["id_to_original_index"]["relations"])
    except (ValueError, TypeError, AttributeError, RecursionError):
        result["error"] = "invalid_protocol"
    except TimeoutError:
        result["error"] = "timeout"
    except Exception:
        result["error"] = "client_error"
    return result
