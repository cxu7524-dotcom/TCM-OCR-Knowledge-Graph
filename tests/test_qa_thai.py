"""Thai voice and QA share the existing Chinese evidence and safety checks."""

from unittest.mock import patch

from app import asr_voice, main
from app.schemas import Answer
from qa import translation
from tests.test_collation import IsolatedStoreCase


class ThaiQaTests(IsolatedStoreCase):
    def ask_thai(self, question):
        return self.request("POST", "/api/qa", {"question": question, "answer_language": "th", "scope": "library"})

    def test_thai_question_uses_chinese_search_and_keeps_source_text(self):
        source = {"index": 1, "page_id": "p1", "line_id": "L01", "quote": "甘草味甘平。"}
        answer = Answer(text="ตามตำรา ชะเอมเทศมีรสหวาน [1]", backend="rag", sources=[source])
        question = "ชะเอมเทศมีรสอะไรตามตำราโบราณ"
        with patch.object(main, "rag_answer", return_value=answer) as rag, \
                patch.object(translation.llm_client, "chat_messages", return_value="古籍记载甘草是什么味道？") as model:
            status, result = self.ask_thai(question)
        self.assertEqual(status, 200)
        self.assertEqual(rag.call_args.args[0], "古籍记载甘草是什么味道？")
        self.assertEqual(rag.call_args.kwargs["original_question"], question)
        self.assertEqual(result["answer_language"], "th")
        self.assertEqual(result["sources"], [source])
        self.assertIn("[1]", result["text"])
        self.assertEqual(result["disclaimer"], translation.TH_DISCLAIMER)
        self.assertEqual(model.call_count, 1)

    def test_personal_dose_request_uses_thai_refusal_without_retrieval(self):
        with patch.object(main, "rag_answer") as rag, \
                patch.object(translation.llm_client, "chat_messages", return_value="我咳嗽该吃多少克甘草？"):
            status, result = self.ask_thai("ฉันไอ ควรกินชะเอมเทศกี่กรัม")
        self.assertEqual(status, 200)
        self.assertEqual(result["backend"], "boundary")
        self.assertTrue(result["refused"])
        self.assertEqual(result["answer_language"], "th")
        rag.assert_not_called()

    def test_thai_uses_offline_whisper_th(self):
        self.assertEqual(asr_voice.normalize_lang("th"), "th")
        self.assertEqual(asr_voice.LANGS["th"]["whisper"], "th")
        self.assertEqual(asr_voice.LANGS["th"]["browser"], "th-TH")
