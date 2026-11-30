"""Check that final ablations affect only their intended mechanism."""

from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from chunking_config import ChunkingConfig
from semantic_chunker import create_first_chunk, semantic_chunk


class FinalAblationTests(unittest.TestCase):
    def test_weights_change_argmax_while_length_filter_and_optional_cut_remain(self):
        config = ChunkingConfig(4, 6, 8, risk_weight=0.0)
        short = "Câu đầu. Câu hai. Câu ba. Câu bốn."
        text = short + " Câu năm. Câu sáu."

        def fake_drop(boundary):
            return {0: None, 1: 0.8, 2: 0.2, 3: 0.1, 4: None}[boundary.position]

        with patch("boundary_scorer.calculate_boundary_semantic_drop", side_effect=fake_drop), \
                patch("semantic_chunker.calculate_boundary_semantic_drop", side_effect=fake_drop):
            self.assertEqual(create_first_chunk(text, config)[0], "Câu đầu. Câu hai.")
            self.assertEqual(create_first_chunk(text, config, scoring_weights=(0.0, 0.3))[0],
                             "Câu đầu. Câu hai. Câu ba.")
            self.assertEqual(create_first_chunk(text, config, scoring_weights=(0.5, 0.0))[0],
                             "Câu đầu. Câu hai.")
            for weights in ((0.0, 0.3), (0.5, 0.0)):
                self.assertEqual(create_first_chunk(short, config, scoring_weights=weights)[0],
                                 "Câu đầu. Câu hai.")

        with patch("boundary_scorer.calculate_boundary_semantic_drop",
                   side_effect=lambda b: {1: 1.0, 2: 0.9, 3: 0.0}[b.position]):
            self.assertEqual(create_first_chunk(text, config)[0], "Câu đầu. Câu hai. Câu ba.")
            self.assertEqual(create_first_chunk(text, config, scoring_weights=(0.5, 0.0))[0],
                             "Câu đầu. Câu hai.")

    def test_fixed_overlap_overrides_cosine_and_preserves_core_cuts(self):
        config = ChunkingConfig(4, 6, 8, risk_weight=0.0)
        text = "Câu đầu. Câu hai. Câu ba. Câu bốn. Câu năm."
        with patch("boundary_scorer.calculate_boundary_semantic_drop", return_value=0.0), \
                patch("dynamic_overlap.determine_overlap_count", return_value=0) as dynamic:
            cores = semantic_chunk(text, config)
            self.assertEqual(cores, ["Câu đầu. Câu hai. Câu ba.", "Câu bốn. Câu năm."])
            dynamic.reset_mock()
            self.assertEqual(semantic_chunk(text, config, fixed_overlap=0), cores)
            self.assertEqual(semantic_chunk(text, config, fixed_overlap=1),
                             [cores[0], "Câu ba. " + cores[1]])
            self.assertEqual(semantic_chunk(text, config, fixed_overlap=2),
                             [cores[0], "Câu hai. Câu ba. " + cores[1]])
            dynamic.assert_not_called()


if __name__ == "__main__":
    unittest.main()
