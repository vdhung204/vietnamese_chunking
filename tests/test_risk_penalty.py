"""Algorithmic control for the penalty, independent of corpus measurements."""

from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from boundary_scorer import score_boundaries
from boundary import create_candidate_boundaries
from chunking_config import ChunkingConfig
from semantic_chunker import create_first_chunk
from sentence_splitter import split_sentences


class RiskPenaltyTests(unittest.TestCase):
    def test_penalty_reverses_production_argmax(self):
        text = "Mở đầu. Nếu mưa. Thì hoãn. Kết thúc. Ghi lại."
        sentences = split_sentences(text)
        config = ChunkingConfig(4, 5, 6, "whitespace", "regex", risk_weight=0.0)
        with_risk = replace(config, risk_weight=0.6)
        boundaries = create_candidate_boundaries(sentences)
        # Candidates after sentences 2 and 3 are valid. Only the first
        # matches the real dependency rule. With fixed drops it leads by 0.5.
        with patch("boundary_scorer.calculate_boundary_semantic_drop",
                   side_effect=lambda boundary: {1: 0.8, 2: 0.2}[boundary.position]):
            self.assertEqual(score_boundaries(boundaries, config)[1:3], [0.5, 0.0])
            self.assertAlmostEqual(score_boundaries(boundaries, with_risk)[1], -0.1)
            self.assertEqual(create_first_chunk(text, config),
                             ("Mở đầu. Nếu mưa.", "Thì hoãn. Kết thúc. Ghi lại."))
            self.assertEqual(create_first_chunk(text, with_risk),
                             ("Mở đầu. Nếu mưa. Thì hoãn.", "Kết thúc. Ghi lại."))


if __name__ == "__main__":
    unittest.main()
