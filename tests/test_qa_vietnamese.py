"""Vietnamese input uses the same Chinese grounding and refusal rules."""

from unittest.mock import patch

from app import asr_voice, main
from app.schemas import Answer
from qa import translation
from tests.test_collation import IsolatedStoreCase


class VietnameseQaTests(IsolatedStoreCase):
    source = {"index": 1, "page_id": "p1", "line_id": "L01", "quote": "甘草味甘、性平。"}

    def ask(self, question="Cam thảo có tính vị gì?"):
        return self.request("POST", "/api/qa", {
            "question": question, "answer_language": "vi", "scope": "library",
        })

    def test_chinese_retrieval_and_vietnamese_answer_keep_the_original_sources(self):
        for reply, expected_language in (("Cam thảo có vị ngọt, tính bình [1].", "vi"),
                                         ("Cam thảo có vị ngọt [2].", "zh")):
            with self.subTest(language=expected_language):
                base_text = "甘草味甘，性平 [1]。"
                answer = Answer(text=base_text, backend="rag", sources=[self.source])
                with patch.object(main, "rag_answer", return_value=answer) as rag, \
                        patch.object(translation.llm_client, "chat_messages", side_effect=[
                            "甘草的性味是什么？", reply, reply,
                        ]):
                    status, output = self.ask()
                self.assertEqual(status, 200)
                self.assertEqual(rag.call_args.args[0], "甘草的性味是什么？")
                self.assertEqual(output["sources"], [self.source])
                self.assertEqual(output["answer_language"], expected_language)
                if expected_language == "vi":
                    self.assertIn(reply, output["text"])
                    self.assertEqual(output["disclaimer"], translation.VI_DISCLAIMER)
                else:
                    self.assertIn("已显示中文回答", output["translation_notice"])
                    self.assertEqual(output["text"], base_text)

    def test_personal_dose_request_is_refused_before_retrieval(self):
        with patch.object(main, "rag_answer") as rag, \
                patch.object(translation.llm_client, "chat_messages",
                             return_value="我咳嗽应该吃多少克麻黄？") as model:
            status, result = self.ask("Tôi bị ho, nên uống bao nhiêu gam ma hoàng?")
        self.assertEqual(status, 200)
        self.assertTrue(result["refused"])
        self.assertEqual(result["backend"], "boundary")
        self.assertEqual(result["answer_language"], "vi")
        rag.assert_not_called()
        self.assertEqual(model.call_count, 1)

    def test_unavailable_query_translation_does_not_search_the_index(self):
        with patch.object(main, "rag_answer") as rag, \
                patch.object(translation.llm_client, "chat_messages", return_value=None):
            status, _ = self.ask()
        self.assertEqual(status, 503)
        rag.assert_not_called()

    def test_local_asr_routes_vietnamese_to_the_vi_model_token(self):
        self.assertEqual(asr_voice.normalize_lang("vi"), "vi")
        self.assertEqual(asr_voice.LANGS["vi"]["browser"], "vi-VN")
        self.assertEqual(asr_voice.LANGS["vi"]["whisper"], "vi")
