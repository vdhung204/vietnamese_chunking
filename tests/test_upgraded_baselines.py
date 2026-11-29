from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from baseline_chunker import fixed_sentence_chunks, paragraph_chunks
from chunk_spans import align_chunk_spans


class UpgradedBaselineTests(unittest.TestCase):
    def test_fixed_180_sentence_overlap_and_order(self):
        text = "A B. C D. E F. G H."
        chunks = fixed_sentence_chunks(text, target_size=4, overlap_sentences=1)
        self.assertEqual(chunks, ["A B. C D.", "C D. E F.", "E F. G H."])
        spans = align_chunk_spans(text, chunks)
        self.assertEqual(spans, [(0, 9), (5, 14), (10, 19)])

    def test_long_sentence_is_kept_and_loop_progresses(self):
        text = "alpha beta gamma. C. D."
        chunks = fixed_sentence_chunks(text, target_size=2, overlap_sentences=1)
        self.assertEqual(chunks[0], "alpha beta gamma.")
        self.assertEqual(chunks[-1], "C. D.")
        self.assertTrue(all(chunk.strip() for chunk in chunks))

    def test_paragraph_chunker_uses_original_blank_line_boundaries(self):
        text = "  Đoạn một.\nTiếp tục. \n\nĐoạn hai.\r\n\r\n Đoạn ba.  "
        self.assertEqual(paragraph_chunks(text), [
            "Đoạn một.\nTiếp tục.", "Đoạn hai.", "Đoạn ba."
        ])
        self.assertEqual(paragraph_chunks(" \n "), [])

    def test_whitespace_and_token_mode_are_explicit(self):
        text = "Một câu có nhiều từ. Câu thứ hai ở đây."
        whitespace = fixed_sentence_chunks(text, 4, 0, length_unit="whitespace")
        self.assertGreater(len(whitespace), 1)

        class TokenCounter:
            @staticmethod
            def content_token_count(value):
                return len(value.replace("nhiều", "nhiề u").split())

        token_chunks = fixed_sentence_chunks(text, 5, 0, length_unit="encoder_tokens",
                                             encoder=TokenCounter())
        self.assertTrue(token_chunks)


if __name__ == "__main__":
    unittest.main()
