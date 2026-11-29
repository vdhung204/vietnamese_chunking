from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sentence_splitter import split_sentence_spans, split_sentences


class SentenceSplitterTests(unittest.TestCase):
    def assert_source_spans(self, text, splitter):
        spans = split_sentence_spans(text, splitter)
        self.assertEqual([span.text for span in spans], split_sentences(text, splitter))
        self.assertEqual([span.start for span in spans], sorted(span.start for span in spans))
        for span in spans:
            self.assertEqual(text[span.start:span.end], span.text)
        return spans

    def test_vietnamese_sentences_abbreviation_decimal_date_and_quotes(self):
        text = ('ThS. Nguyễn An họp ngày 12.05.2024 lúc 9.30. '
                'Ông nói: "Nếu trời mưa thì buổi học chuyển sang trực tuyến." Sau đó, '
                'mọi người ra về.')
        spans = self.assert_source_spans(text, "underthesea")
        self.assertEqual(len(spans), 3)
        self.assertIn("12.05.2024", spans[0].text)
        self.assertIn('"Nếu trời mưa thì buổi học chuyển sang trực tuyến."', spans[1].text)
        self.assertTrue(spans[1].text.endswith('"'))

    def test_multiline_paragraphs_preserve_order_and_source_offsets(self):
        text = "Câu đầu tiên.\n\nCâu thứ hai tiếp tục.\nCâu thứ ba."
        spans = self.assert_source_spans(text, "underthesea")
        self.assertEqual([span.text for span in spans],
                         ["Câu đầu tiên.", "Câu thứ hai tiếp tục.", "Câu thứ ba."])
        self.assertLess(spans[0].end, spans[1].start)

    def test_standalone_closing_punctuation_is_not_omitted(self):
        text = 'Anh ấy hỏi "Trời mưa?".Cả lớp đồng ý. (Có bão.).'
        spans = self.assert_source_spans(text, "underthesea")
        actual = "".join("".join(span.text.split()) for span in spans)
        self.assertEqual(actual, "".join(text.split()))
        self.assertTrue(spans[0].text.endswith('?".'))

    def test_long_sentence_and_linking_constructions_are_preserved(self):
        long_sentence = "Đây là một câu rất dài " + "và tiếp tục " * 80 + "đến hết câu."
        text = (long_sentence + " Nếu trời mưa thì đường trơn. Vì mưa lớn nên xe đi chậm. "
                "Tuy vất vả nhưng nhóm vẫn hoàn thành.")
        spans = self.assert_source_spans(text, "underthesea")
        self.assertEqual(spans[0].text, long_sentence)
        self.assertEqual(len(spans), 4)
        self.assertIn("Nếu trời mưa thì", spans[1].text)
        self.assertIn("Vì mưa lớn nên", spans[2].text)
        self.assertIn("Tuy vất vả nhưng", spans[3].text)

    def test_empty_input_and_legacy_mode(self):
        for splitter in ("regex", "underthesea"):
            self.assertEqual(split_sentences(" \n\t ", splitter), [])
        text = "Một câu. Câu thứ hai?"
        self.assertEqual(split_sentences(text, "regex"), ["Một câu.", "Câu thứ hai?"])
        self.assert_source_spans(text, "regex")


if __name__ == "__main__":
    unittest.main()
