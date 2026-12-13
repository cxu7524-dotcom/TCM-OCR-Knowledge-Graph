"""Verify language routing preserves Chinese evidence and the original safety rules."""

from unittest.mock import patch

from app import asr_voice, main
from app.schemas import Answer
from qa import prompt, translation
from tests.test_collation import IsolatedStoreCase


class AseanQaTests(IsolatedStoreCase):
    examples = (
        ("en", "What is recorded about licorice?", "The text mentions licorice [1]."),
        ("id", "Apa yang dicatat tentang akar manis?", "Naskah ini menyebutkan akar manis [1]."),
        ("ms", "Apakah yang tercatat tentang akar manis?", "Manuskrip ini menyatakan tentang akar manis [1]."),
        ("lo", "ຕຳລາບອກຫຍັງກ່ຽວກັບຮາກຊະເອມ?", "ຕຳລາກ່າວເຖິງຮາກຊະເອມ [1]."),
        ("my", "ကျမ်းမှာ နွယ်ချိုအကြောင်း ဘာရေးထားသလဲ။", "ကျမ်းတွင် နွယ်ချိုအကြောင်း ဖော်ပြထားသည် [1]။"),
    )

    def test_language_variant_reuses_chinese_search_and_native_answer_prompt(self):
        for code, question, reply in self.examples:
            with self.subTest(language=code):
                source = {"index": 1, "page_id": "p1", "line_id": "L01", "quote": "甘草味甘。"}
                answer = Answer(text=reply + " [9]", backend="rag", sources=[source])
                with patch.object(main, "rag_answer", return_value=answer) as rag, \
                        patch.object(translation.llm_client, "chat_messages", return_value="古籍对甘草有什么记载？"):
                    status, result = self.request("POST", "/api/qa", {
                        "scope": "library", "answer_language": code, "question": question,
                    })
                self.assertEqual(status, 200)
                self.assertEqual(rag.call_args.args[0], "古籍对甘草有什么记载？")
                language = translation.LANGUAGES[code]
                messages = prompt.build_messages("甘草", [], original_question=question, language=language)
                self.assertIn(question, messages[-1]["content"])
                self.assertIn(language.name, messages[0]["content"])
                self.assertEqual(result["answer_language"], code)
                self.assertIn(reply, result["text"])
                self.assertNotIn("[9]", result["text"])
                self.assertEqual(result["sources"], [source])
                self.assertEqual(result["disclaimer"], language.disclaimer)
                self.assertEqual(asr_voice.LANGS[code]["whisper"], code)

    def test_burmese_dose_request_is_never_sent_to_retrieval(self):
        with patch.object(main, "rag_answer") as rag, \
                patch.object(translation.llm_client, "chat_messages", return_value="我咳嗽吃多少克甘草？"):
            status, result = self.request("POST", "/api/qa", {
                "scope": "library", "answer_language": "my", "question": "ချောင်းဆိုးရင် နွယ်ချို ဘယ်နှဂရမ် သောက်ရမလဲ။",
            })
        self.assertEqual(status, 200)
        self.assertTrue(result["refused"])
        self.assertEqual(result["answer_language"], "my")
        rag.assert_not_called()
