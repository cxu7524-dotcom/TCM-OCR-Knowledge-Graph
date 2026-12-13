"""Search retries preserve the original safety boundary, scope and evidence."""

from unittest.mock import patch

from app import main
from app.schemas import Answer
from qa import prompt, rag, translation
from tests.test_collation import IsolatedStoreCase
from tests.test_qa_modes import HITS, META


class QaSearchToolsTests(IsolatedStoreCase):
    def test_localized_override_is_the_exact_search_and_still_returns_english(self):
        answer = Answer(text="The source mentions licorice [1].", backend="rag",
                        sources=[{"index": 1, "page_id": "p1", "quote": "甘草"}])
        with patch.object(main, "rag_answer", return_value=answer) as query, \
                patch.object(translation.llm_client, "chat_messages",
                             return_value="古籍里对桂枝有什么记载？"):
            status, result = self.request("POST", "/api/qa", {
                "question": "How is cinnamon described?", "answer_language": "en", "scope": "library",
                "search_override": "甘草 古籍记载",
            })
        self.assertEqual(status, 200)
        self.assertTrue(query.call_args.kwargs["exact_search"])
        self.assertEqual(query.call_args.args[0], "甘草 古籍记载")
        self.assertEqual(result["requested_answer_language"], "en")
        self.assertEqual(result["search_question"], "甘草 古籍记载")
        self.assertEqual(result["sources"], answer.sources)

    def test_correction_cannot_bypass_safety_boundary_of_original_question(self):
        with patch.object(main, "rag_answer") as query, \
                patch.object(translation.llm_client, "chat_messages", return_value="我咳嗽该吃多少克甘草？"):
            status, result = self.request("POST", "/api/qa", {
                "question": "How much licorice should I take for my cough?", "answer_language": "en",
                "scope": "library", "search_override": "古籍里的甘草",
            })
        self.assertEqual(status, 200)
        self.assertEqual(result["backend"], "boundary")
        self.assertNotIn("broader_scopes", result)
        query.assert_not_called()

    def test_invalid_override_is_rejected_before_model_calls(self):
        for changes in ({"search_override": "English"}, {"answer_language": ""}, {"scope": "chat"}):
            with self.subTest(changes=changes), patch.object(translation.llm_client, "chat_messages") as model:
                status, _ = self.request("POST", "/api/qa", {
                    "question": "Licorice", "answer_language": "en", "scope": "library",
                    "search_override": "甘草", **changes,
                })
                self.assertEqual(status, 400)
                model.assert_not_called()

    def test_page_without_evidence_offers_its_book_and_the_library(self):
        answer = Answer(text="本页未检索到相关内容。", refused=True, backend="rag",
                        retrieval={"grounding_status": "none"})
        with patch.object(main, "rag_answer", return_value=answer), \
                patch.object(main.store, "get_page_metadata", return_value={"book_id": "book-1"}):
            status, result = self.request("POST", "/api/qa", {
                "question": "甘草的性味是什么？", "scope": "page", "page_id": self.ocr.page_id,
            })
        self.assertEqual(status, 200)
        self.assertEqual(result["grounding_status"], "none")
        self.assertEqual(result["broader_scopes"], [{"scope": "book", "book_id": "book-1"}, {"scope": "library"}])

    def test_rag_preserves_related_sources_without_claiming_direct_support(self):
        message = f"原文仅提到甘草 [1]。{prompt.INSUFFICIENT_EVIDENCE_MARK}"
        with patch.object(rag, "retrieve", return_value=(HITS, dict(META))) as query, \
                patch.object(rag.llm_client, "chat_messages", return_value=message):
            answer = rag.rag_answer("那这种药呢？", exact_search=True, history=[{"role": "user", "content": "桂枝"}])
        self.assertEqual(query.call_args.args[0], "那这种药呢？")
        self.assertEqual(answer.retrieval["search_query"], "那这种药呢？")
        self.assertEqual(answer.retrieval["grounding_status"], "related")
        self.assertNotIn(prompt.INSUFFICIENT_EVIDENCE_MARK, answer.text)
        self.assertTrue(answer.sources)
