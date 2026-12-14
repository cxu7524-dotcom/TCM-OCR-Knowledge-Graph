# -*- coding: utf-8 -*-
"""强化可溯源智能问答回归测试：云端 LLM、严格三态拒答、本库结构化检索、外部古籍 Web RAG 与缓存隔离。"""

from __future__ import annotations

import json
import os
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from app import main, store
from app.config import CONFIG
from app.schemas import Block
from qa import corpus_search, llm_client, prompt as prompt_mod, rag, web_rag
from tests.test_collation import IsolatedStoreCase
from tests.test_qa_modes import HITS, META

ROOT = Path(__file__).resolve().parents[1]


class _FakeHttpResp:
    def __init__(self, body: dict):
        self._raw = json.dumps(body, ensure_ascii=False).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return self._raw


class CloudLlmClientTests(unittest.TestCase):
    def test_cloud_chat_messages_uses_openai_compat_and_bearer(self):
        cloud_cfg = replace(
            CONFIG,
            llm=replace(
                CONFIG.llm,
                backend="cloud",
                base_url="https://api.example.invalid/v1",
                model="deepseek-chat",
                thinking="disabled",
            ),
        )
        resp = _FakeHttpResp({"choices": [{"message": {"content": "理中汤温中祛寒 [1]。"}}]})
        with patch.dict(os.environ, {"TCM_LLM_API_KEY": "test-secret-key"}), \
                patch.object(llm_client, "CONFIG", cloud_cfg), \
                patch("urllib.request.build_opener") as opener:
            opener.return_value.open.return_value = resp
            self.assertTrue(llm_client.llm_available())
            out = llm_client.chat_messages([{"role": "user", "content": "理中汤"}])
        self.assertEqual(out, "理中汤温中祛寒 [1]。")
        req = opener.return_value.open.call_args.args[0]
        self.assertEqual(req.full_url, "https://api.example.invalid/v1/chat/completions")
        self.assertEqual(req.get_header("Authorization"), "Bearer test-secret-key")
        body = json.loads(req.data.decode("utf-8"))
        self.assertEqual(body["model"], "deepseek-chat")
        self.assertEqual(body["thinking"], {"type": "disabled"})

    def test_api_llm_reports_cloud_ready_without_ollama_probe(self):
        cloud_cfg = replace(
            CONFIG,
            llm=replace(CONFIG.llm, backend="cloud", base_url="https://api.example.invalid/v1", model="DeepSeek-Test"),
        )
        with patch.dict(os.environ, {"TCM_LLM_API_KEY": "secret"}), \
                patch.object(main, "CONFIG", cloud_cfg), \
                patch("urllib.request.urlopen") as urlopen:
            status = main.llm_status()
        urlopen.assert_not_called()
        self.assertTrue(status["ready"])
        self.assertTrue(status["is_cloud"])
        self.assertEqual(status["model"], "DeepSeek-Test")


class StrictClosedBookAndPartialTests(unittest.TestCase):
    def test_default_rag_refuses_when_no_local_evidence(self):
        self.assertFalse(CONFIG.rag.answer_without_evidence)
        empty = dict(META, hits=0, has_evidence=False)
        with patch.object(rag, "retrieve", return_value=([], empty)), \
                patch.object(rag.llm_client, "chat_messages") as chat:
            ans = rag.rag_answer("宇宙飞船的推进原理是什么？", scope="library")
        chat.assert_not_called()
        self.assertTrue(ans.refused)
        self.assertEqual(ans.retrieval["evidence_status"], "insufficient")
        self.assertEqual(ans.retrieval["grounding_status"], "none")
        self.assertTrue(ans.retrieval["allow_web_supplement"])

    def test_partial_marker_sets_partial_evidence_status(self):
        reply = f"当前原文仅记载理中汤药味，未见完整煎服法 [1]。{prompt_mod.PARTIAL_EVIDENCE_MARK}"
        with patch.object(rag, "retrieve", return_value=(HITS, dict(META))), \
                patch.object(rag.llm_client, "chat_messages", return_value=reply):
            ans = rag.rag_answer("理中汤的组成和煎服法是什么？", mode="standard")
        self.assertFalse(ans.refused)
        self.assertNotIn(prompt_mod.PARTIAL_EVIDENCE_MARK, ans.text)
        self.assertEqual(ans.retrieval["evidence_status"], "partial")
        self.assertEqual(ans.retrieval["grounding_status"], "related")

    def test_citation_check_flags_ungrounded_herb_entity(self):
        # FakePassage 原文含麻黄、桂枝、甘草；模型擅自引入“附子”应被轻量核验抓出
        check = corpus_search.verify_answer_citations(
            "本方含麻黄、桂枝、甘草，并可配伍附子回阳 [1]。",
            "这个方子有哪些药？",
            HITS,
        )
        self.assertFalse(check["verified"])
        self.assertIn("附子", check["unmatched_terms"])


class StructuredAndWebRagApiTests(IsolatedStoreCase):
    def _seed_formula_page(self):
        pid = self.ocr.page_id
        blocks = [
            Block(page_id=pid, line_id="R001", block_ref=f"{pid}:R001", reading_order=1,
                  text="理中湯", text_norm="理中汤", bbox=[10, 10, 40, 80], source_hash="h1"),
            Block(page_id=pid, line_id="R002", block_ref=f"{pid}:R002", reading_order=2,
                  text="治中氣不運自利不渴", text_norm="治中气不运自利不渴", bbox=[50, 10, 80, 120], source_hash="h2"),
            Block(page_id=pid, line_id="R003", block_ref=f"{pid}:R003", reading_order=3,
                  text="人參白朮乾薑甘草", text_norm="人参白术干姜甘草", bbox=[90, 10, 120, 120], source_hash="h3"),
        ]
        conn = store.connect()
        try:
            conn.execute("UPDATE pages SET is_demo=0 WHERE page_id=?", (pid,))
            conn.execute("DELETE FROM blocks WHERE page_id=?", (pid,))
            for b in blocks:
                conn.execute(
                    "INSERT INTO blocks(page_id, line_id, block_ref, reading_order, text, text_norm, bbox, conf, kind, quote, source_hash) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, 0.98, 'body', ?, ?)",
                    (b.page_id, b.line_id, b.block_ref, b.reading_order, b.text, b.text_norm,
                     json.dumps(b.bbox), b.text, b.source_hash),
                )
            formula_payload = {
                "page_id": pid,
                "formulas": [{
                    "page_id": pid,
                    "name_field": {"value": "理中湯", "source": {"sources": [{"block_ref": f"{pid}:R001", "line_id": "R001"}]}},
                    "composition": {"text": "人參白朮乾薑甘草", "sources": [{"block_ref": f"{pid}:R003", "line_id": "R003"}]},
                    "context": {"text": "理中湯治中氣不運自利不渴人參白朮乾薑甘草", "sources": [
                        {"block_ref": f"{pid}:R001", "line_id": "R001"},
                        {"block_ref": f"{pid}:R002", "line_id": "R002"},
                        {"block_ref": f"{pid}:R003", "line_id": "R003"},
                    ]},
                    "rows": [
                        {"herb": {"value": "人参", "source": {"sources": [{"block_ref": f"{pid}:R003", "line_id": "R003"}]}}},
                        {"herb": {"value": "白术", "source": {"sources": [{"block_ref": f"{pid}:R003", "line_id": "R003"}]}}},
                    ],
                }],
            }
            conn.execute(
                "INSERT OR REPLACE INTO formula_extractions(page_id, payload) VALUES (?, ?)",
                (pid, json.dumps(formula_payload, ensure_ascii=False)),
            )
            conn.commit()
        finally:
            conn.close()

    def test_deterministic_formula_count_and_herb_reverse_lookup(self):
        self._seed_formula_page()
        status, res_count = self.request("POST", "/api/qa", {"question": "当前一共识别了多少个方剂？", "scope": "library"})
        self.assertEqual(status, 200)
        self.assertFalse(res_count["refused"])
        self.assertEqual(res_count["backend"], "structured")
        self.assertIn("理中湯", res_count["text"])
        self.assertFalse(res_count["allow_web_supplement"])
        self.assertTrue(res_count["sources"])

        status, res_herb = self.request("POST", "/api/qa", {"question": "哪些方剂含有人参？", "scope": "library"})
        self.assertEqual(status, 200)
        self.assertFalse(res_herb["refused"])
        self.assertIn("理中湯", res_herb["text"])
        self.assertEqual(res_herb["sources"][0]["page_id"], self.ocr.page_id)

    def test_web_supplement_caches_and_isolates_from_formal_kb(self):
        self._seed_formula_page()
        pages_before = len(store.list_pages())
        fake_sources = [{
            "site": "中文维基文库",
            "domain": "zh.wikisource.org",
            "title": "傷寒論/辨霍亂病脈證并治",
            "quote": "理中丸方：人參、甘草炙、白朮、乾薑各三兩。治霍亂寒多不用水者。",
            "url": "https://zh.wikisource.org/wiki/test",
            "fetched_at": "2026-12-13 20:50",
            "source_grade": "古籍文献库",
        }]
        with patch.object(web_rag, "_search_wikisource", return_value=fake_sources) as search_mock, \
                patch.object(web_rag.llm_client, "llm_available", return_value=True), \
                patch.object(web_rag.llm_client, "chat_messages", return_value="《伤寒论》载理中丸由人参、炙甘草、白术、干姜组成 [W1]。"):
            status1, r1 = self.request("POST", "/api/qa/web-supplement", {
                "question": "理中汤的组成是什么？",
                "local_status": "partial",
            })
            status2, r2 = self.request("POST", "/api/qa/web-supplement", {
                "question": "理中汤的组成是什么？",
                "local_status": "partial",
            })
        self.assertEqual((status1, status2), (200, 200))
        self.assertEqual(r1["status"], "ok")
        self.assertFalse(r1["cached"])
        self.assertTrue(r2["cached"])
        self.assertEqual(search_mock.call_count, 1)
        self.assertEqual(r1["sources"][0]["site"], "中文维基文库")
        self.assertTrue(r1["sources"][0]["cited"])
        # 外部补充绝不能污染正式古籍库 pages 表
        self.assertEqual(len(store.list_pages()), pages_before)

    def test_web_supplement_blocks_out_of_scope_medical_advice(self):
        with patch.object(web_rag, "_search_wikisource") as search_mock:
            status, res = self.request("POST", "/api/qa/web-supplement", {
                "question": "我咳嗽该吃多少克麻黄能根治？",
            })
        self.assertEqual(status, 200)
        self.assertEqual(res["status"], "blocked")
        search_mock.assert_not_called()

    def test_web_supplement_falls_back_to_stale_cache_on_network_error(self):
        key = web_rag._cache_key("桂枝汤组成", "wikisource")
        web_rag._write_cache(key, "桂枝汤组成", "wikisource", {
            "status": "ok",
            "text": "缓存的桂枝汤外部原文 [W1]。",
            "sources": [{"index": 1, "site": "中文维基文库", "title": "傷寒論", "quote": "桂枝三兩芍藥三兩", "url": "https://zh.wikisource.org/wiki/x", "cited": True}],
            "cached": False,
            "provider": "wikisource",
        })
        with patch.object(web_rag, "_active_providers", return_value=["wikisource"]), \
                patch.object(web_rag, "_search_wikisource", side_effect=TimeoutError("offline")):
            res = web_rag.web_supplement_answer("桂枝汤组成", force_refresh=True)
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["cached"])
        self.assertIn("缓存", res["note"])


class FrontendDrawerRemovalAndDualQaTests(unittest.TestCase):
    def test_drawer_removed_and_smart_qa_upgraded(self):
        html = (ROOT / "app" / "web" / "index.html").read_text(encoding="utf-8")
        views = (ROOT / "app" / "web" / "workbench-views.js").read_text(encoding="utf-8")
        self.assertNotIn('id="qaDrawer"', html)
        self.assertNotIn('id="qaHandle"', html)
        self.assertIn('id="btnAskCurrentPage"', html)
        self.assertIn('id="sqWebModes"', html)
        for token in ('data-web="off"', 'data-web="smart"', 'data-web="compare"'):
            self.assertIn(token, html)
        for token in ("/api/qa/web-supplement", "sq-local-card", "sq-web-card", "去人工校勘", "WEB_POLICIES"):
            self.assertIn(token, views)


if __name__ == "__main__":
    unittest.main()
