# -*- coding: utf-8 -*-
"""书级问答隔离：所有存储与模型调用均使用内存替身。"""
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from fastapi import HTTPException
from app import main
from app.schemas import Answer, Block, Book, Evidence
from qa import generate, index, kb, rag


def entry(pid, no, text):
    block = Block(page_id=pid, line_id="l1", text=text, text_norm=text,
                  bbox=[0, 0, 1, 1], source_hash=pid, block_ref=pid + "#1")
    return {"page": {"page_id": pid, "page_no": no, "is_demo": False},
            "blocks": [block], "entities": [], "triples": []}


def snapshot(title="甲书"):
    return {"book": Book(book_id="a", title=title), "pages": [entry("a1", 2, "甘草主治咳嗽"), entry("a2", 3, "甘草原文")]}


class BookQaTests(unittest.TestCase):
    def test_book_and_page_validation(self):
        with patch.object(main.store, "read_knowledge_snapshot", return_value=snapshot()), \
             patch.object(main, "_book_qa", return_value=Answer(text="ok")) as query, \
             patch.object(main.store, "log_qa"), patch.object(main, "page_banner", return_value={}):
            result = main.ask({"question": "甘草", "book_id": "a", "scope": "library"})
            self.assertIsNone(query.call_args.args[2])
            self.assertEqual(result["book_id"], "a")
            main.ask({"question": "甘草", "book_id": "a", "page_id": "a1"})
            self.assertEqual(query.call_args.args[2], "a1")
            for invalid in ("b1", "loose", "missing", ""):
                with self.assertRaises(HTTPException):
                    main.ask({"question": "甘草", "book_id": "a", "page_id": invalid})
        with patch.object(main.store, "read_knowledge_snapshot", return_value=None):
            with self.assertRaises(HTTPException):
                main.ask({"question": "甘草", "book_id": "missing"})
        with self.assertRaises(HTTPException):
            main.ask({"question": "甘草", "book_id": "__unassigned__"})

    def test_graph_aggregate_preserves_inline_citations(self):
        answers = [Answer(text="[1] 甘草原文 [7]", objects=[{"page_id": "a1"}],
                          evidences=[Evidence(page_id="a1")]),
                   Answer(text="[1] 第二页 [8]", objects=[{"page_id": "a2"}],
                          evidences=[Evidence(page_id="a2")])]
        config = replace(main.CONFIG, rag=replace(main.CONFIG.rag, enabled=False))
        with patch.object(main, "CONFIG", config), patch.object(main, "graph_qa_answer", side_effect=answers):
            result = main._book_qa("问题", snapshot(), None, "fast", None)
        self.assertEqual([o["page_id"] for o in result.objects], ["a1", "a2"])
        self.assertEqual(result.text, "甘草原文 [7]\n\n第二页 [8]")

    def test_literal_generates_once_from_selected_pages(self):
        snap = snapshot()
        for item in snap["pages"]:
            item["blocks"][0].block_ref = "historical-ref"
        config = replace(main.CONFIG, rag=replace(main.CONFIG.rag, enabled=False),
                         qa=replace(main.CONFIG.qa, max_evidence=3))
        gen_config = replace(generate.CONFIG, llm=replace(generate.CONFIG.llm, backend="ollama", base_url="http://127.0.0.1:11434"))
        with patch.object(main, "CONFIG", config), patch.object(generate, "CONFIG", gen_config), \
             patch.object(main, "graph_qa_answer", return_value=None), \
             patch.object(generate.llm_client, "llm_available", return_value=True), \
             patch.object(generate.llm_client, "chat", return_value="答复") as chat:
            result = main._book_qa("甘草", snap, None, "fast", None)
            self.assertEqual(chat.call_count, 1)
            self.assertEqual({ev.page_id for ev in result.evidences}, {"a1", "a2"})
            self.assertEqual({ev.page_id for ev in chat.call_args.args[1]}, {"a1", "a2"})
            chat.reset_mock()
            result = main._book_qa("甘草", snap, "a2", "fast", None)
            self.assertEqual(chat.call_count, 1)
            self.assertEqual([ev.page_id for ev in result.evidences], ["a2"])
            chat.reset_mock()
            main._book_qa("甘草", {"pages": []}, None, "fast", None)
            chat.assert_not_called()

    def test_literal_candidates_are_sorted_and_capped(self):
        config = replace(main.CONFIG, rag=replace(main.CONFIG.rag, enabled=False),
                         qa=replace(main.CONFIG.qa, max_evidence=2))
        candidates = [([Evidence(page_id="a1", score=20), Evidence(page_id="a1", score=30)], []),
                      ([Evidence(page_id="a2", score=40)], [])]
        with patch.object(main, "CONFIG", config), \
             patch.object(main, "graph_qa_answer", return_value=None), \
             patch.object(main, "retrieve_with_trace", side_effect=candidates), \
             patch.object(main, "generate_answer", return_value=Answer()) as generated:
            main._book_qa("甘草", snapshot(), None, "fast", None)
        self.assertEqual([(e.page_id, e.score) for e in generated.call_args.args[1]],
                         [("a2", 40), ("a1", 30)])
        self.assertEqual(generated.call_count, 1)

    def test_book_rag_without_evidence_uses_literal_fallback(self):
        config = replace(main.CONFIG, rag=replace(main.CONFIG.rag, enabled=True))
        rag_config = replace(rag.CONFIG, rag=replace(rag.CONFIG.rag, answer_without_evidence=True))
        gen_config = replace(generate.CONFIG, llm=replace(generate.CONFIG.llm, backend="ollama", base_url="http://127.0.0.1:11434"))
        with patch.object(main, "CONFIG", config), patch.object(rag, "CONFIG", rag_config), \
             patch.object(generate, "CONFIG", gen_config), \
             patch.object(main, "graph_qa_answer", return_value=None), \
             patch.object(rag, "retrieve", return_value=([], {"has_evidence": False})), \
             patch.object(rag.llm_client, "chat_messages") as open_chat, \
             patch.object(generate.llm_client, "llm_available", return_value=True), \
             patch.object(generate.llm_client, "chat", return_value="答复") as chat:
            result = main._book_qa("甘草", snapshot(), None, "standard", None)
            open_chat.assert_not_called()
            self.assertEqual(chat.call_count, 1)
            self.assertEqual({ev.page_id for ev in result.evidences}, {"a1", "a2"})

    def test_no_book_evidence_never_calls_model(self):
        config = replace(main.CONFIG, rag=replace(main.CONFIG.rag, enabled=True))
        rag_config = replace(rag.CONFIG, rag=replace(rag.CONFIG.rag, answer_without_evidence=True))
        gen_config = replace(generate.CONFIG, llm=replace(generate.CONFIG.llm, backend="ollama", base_url="http://127.0.0.1:11434"))
        with patch.object(main, "CONFIG", config), patch.object(rag, "CONFIG", rag_config), \
             patch.object(generate, "CONFIG", gen_config), \
             patch.object(main, "graph_qa_answer", return_value=None), \
             patch.object(rag, "retrieve", return_value=([], {"has_evidence": False})), \
             patch.object(rag.llm_client, "chat_messages") as open_chat, \
             patch.object(generate.llm_client, "chat") as chat:
            main._book_qa("不存在的字词", snapshot(), None, "standard", None)
            main._book_qa("甘草", {"pages": []}, None, "standard", None)
            open_chat.assert_not_called()
            chat.assert_not_called()

    def test_snapshot_filter_checks_page_ref_and_current_block(self):
        block = entry("a1", 1, "甘草原文")["blocks"][0]
        stale = replace(block, text="甘草旧文")
        wrong_ref = replace(block, block_ref="other")
        candidates = [kb.Passage(pid=str(i), page_id="a1", book="甲", text=b.text,
                                 embed_text=b.text, blocks=[b])
                      for i, b in enumerate([stale, wrong_ref, block])]
        fake = SimpleNamespace(status=lambda: {}, available=lambda: True,
                               search=unittest.mock.Mock(return_value=[(p, 0.9) for p in candidates]))
        config = replace(rag.CONFIG, rag=replace(rag.CONFIG.rag, enabled=True))
        with patch.object(rag, "CONFIG", config), patch.object(rag, "get_index", return_value=fake):
            hits, _ = rag.retrieve("甘草", allowed_page_ids={"a1"}, snapshot_blocks={"a1": [block]})
        self.assertEqual([p.pid for p, _ in hits], ["2"])

    def test_boundary_does_not_enter_book_retrieval(self):
        with patch.object(main.store, "read_knowledge_snapshot", return_value=snapshot()), \
             patch.object(main, "is_out_of_scope", return_value=True), \
             patch.object(main, "_book_qa") as query, patch.object(main.store, "log_qa"), \
             patch.object(main, "page_banner", return_value={}):
            result = main.ask({"book_id": "a", "question": "个人诊疗"})
            self.assertTrue(result["refused"])
            query.assert_not_called()

    def test_current_label_preserves_provenance(self):
        result = {"evidences": [{"page_id": "a1", "quote": "甘草", "bbox": [0, 0, 1, 1]}],
                  "sources": [{"page_id": "a1", "quote": "原文"}], "objects": []}
        snap = snapshot("新书名")
        snap["pages"][0]["page"]["page_no"] = 8
        main._decorate_book_qa(result, snap, "a")
        self.assertEqual(result["sources"][0]["label"], "《新书名》 · 第 8 页")
        self.assertEqual(result["evidences"][0]["bbox"], [0, 0, 1, 1])
        self.assertEqual(result["evidences"][0]["quote"], "甘草")

    def test_semantic_filter_before_top_k(self):
        passages = [kb.Passage(pid=f"b{i}", page_id="b", book="乙", text="甘草", embed_text="甘草") for i in range(20)]
        passages.append(kb.Passage(pid="a", page_id="a1", book="甲", text="甘草", embed_text="甘草"))
        ix = index.SemanticIndex(dim=2, pids=[p.pid for p in passages],
                                 matrix=([ [1.0, 0.0] for _ in range(20)] + [[0.5, 0.5]]), signature="v")
        with patch.object(ix, "available", return_value=True), patch.object(index, "_HAS_NUMPY", False), \
             patch.object(index.embed_mod, "embed_one", return_value=[1.0, 0.0]), \
             patch.object(kb, "corpus_signature", return_value="v"), patch.object(kb, "build_passages", return_value=passages):
            self.assertEqual(ix.search("甘草", top_k=1, allowed_page_ids={"a1"})[0][0].page_id, "a1")
            self.assertEqual(ix.search("甘草", allowed_page_ids=set()), [])
            self.assertEqual(ix.search("甘草", top_k=1)[0][0].page_id, "b")
            ix.signature = "old"
            with patch.object(index, "kick_rebuild"):
                self.assertEqual(ix.search("甘草", allowed_page_ids={"a1"}), [])

    def test_retrieve_preserves_old_search_call(self):
        fake = SimpleNamespace(status=lambda: {}, available=lambda: True)
        fake.search = unittest.mock.Mock(return_value=[])
        with patch.object(rag, "get_index", return_value=fake), patch.object(rag, "CONFIG", replace(rag.CONFIG, rag=replace(rag.CONFIG.rag, enabled=True))):
            rag.retrieve("甘草")
            self.assertNotIn("allowed_page_ids", fake.search.call_args.kwargs)
            rag.retrieve("甘草", allowed_page_ids=set())
            self.assertEqual(fake.search.call_args.kwargs["allowed_page_ids"], set())
