from pathlib import Path
import re
import sys
import unittest

import numpy as np
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from encoder import EncoderConfig, EncoderOverflowError, SentenceEncoder


class FakeTokenizer:
    name_or_path = "fake-tokenizer"
    model_max_length = 8

    def encode(self, text, add_special_tokens=True):
        ids = list(range(len(text.split())))
        return [100, *ids, 101] if add_special_tokens else ids

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        offsets = [(match.start(), match.end()) for match in re.finditer(r"\S+", text)]
        return {"input_ids": list(range(len(offsets))), "offset_mapping": offsets}


class FakeModel:
    max_seq_length = 8
    device = "cpu"

    def __init__(self):
        self.calls = []

    def encode(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        return np.asarray([[len(text), 1.0] for text in texts], dtype=np.float32)


class EncoderTests(unittest.TestCase):
    def build(self, policy="error", cache_size=16):
        model = FakeModel()
        encoder = SentenceEncoder(
            EncoderConfig(
                model_name="intfloat/multilingual-e5-base",
                device="cpu",
                batch_size=2,
                overflow_policy=policy,
                cache_size=cache_size,
            ),
            model=model,
            tokenizer=FakeTokenizer(),
        )
        return encoder, model

    def test_role_prefix_special_tokens_and_content_length_are_distinct(self):
        encoder, _ = self.build()
        self.assertEqual(encoder.content_token_count("one two"), 2)
        self.assertEqual(encoder.input_token_count("one two", "query"), 5)
        self.assertEqual(encoder.input_token_count("one two", "passage"), 5)
        self.assertEqual(encoder.config.prefix_for("similarity"), "query: ")
        self.assertEqual(encoder.max_seq_length, 8)

    def test_batching_cache_and_role_specific_keys(self):
        encoder, model = self.build()
        vectors = encoder.encode_documents(["one two", "one two", "three"])
        self.assertEqual(vectors.shape, (3, 2))
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0][1]["batch_size"], 2)
        self.assertEqual(model.calls[0][0], ["passage: one two", "passage: three"])
        encoder.encode_queries(["one two"])
        self.assertEqual(len(model.calls), 2)
        encoder.encode_documents(["one two"])
        self.assertEqual(len(model.calls), 2)
        self.assertGreater(encoder.cache_info().hits, 0)

    def test_error_policy_rejects_overflow_before_model_call(self):
        encoder, model = self.build(policy="error")
        with self.assertRaises(EncoderOverflowError):
            encoder.encode_documents(["one two three four five six"])
        self.assertEqual(model.calls, [])
        stats = encoder.statistics()
        self.assertEqual(stats["overflow_count"], 1)
        self.assertEqual(stats["actual_truncation_count"], 0)

    def test_explicit_truncate_policy_records_actual_truncation(self):
        encoder, model = self.build(policy="truncate")
        encoder.encode_documents(["one two three four five six"])
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(encoder.statistics()["actual_truncation_count"], 1)

    def test_split_policy_preserves_source_and_encodes_only_in_window_segments(self):
        encoder, model = self.build(policy="split")
        text = "one two three four five six seven eight nine ten eleven"
        pieces = encoder.split_overflow_text(text, "passage")
        self.assertEqual("".join(piece for piece, _start, _end in pieces), text)
        self.assertTrue(all(encoder.input_token_count(piece, "passage") <= 8
                            for piece, _start, _end in pieces))
        vector = encoder.encode_documents([text])
        self.assertEqual(vector.shape, (1, 2))
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(encoder.statistics()["overflow_split_count"], 1)
        self.assertEqual(encoder.statistics()["overflow_split_segments"], len(pieces))
        self.assertEqual(encoder.statistics()["actual_truncation_count"], 0)

    def test_pool_uses_untruncated_length_and_all_pieces_for_one_vector(self):
        backend = Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        backend.enable_truncation(max_length=8)
        tokenizer = type("FastTokenizer", (), {"backend_tokenizer": backend})()
        model = FakeModel()
        encoder = SentenceEncoder(EncoderConfig(model_name="test", device="cpu", overflow_policy="pool"),
                                  model=model, tokenizer=tokenizer)
        text = "một hai ba bốn năm sáu bảy tám chín mười một"
        self.assertEqual(encoder.input_token_count(text), 11)
        self.assertEqual(encoder.encode_documents([text]).shape, (1, 2))
        self.assertEqual("".join(model.calls[0][0]), text)
        self.assertTrue(all(len(piece.split()) <= 8 for piece in model.calls[0][0]))
        self.assertEqual(encoder.statistics()["actual_truncation_count"], 0)

    def test_configured_window_cannot_exceed_model_window(self):
        with self.assertRaises(ValueError):
            SentenceEncoder(
                EncoderConfig(model_name="test", device="cpu", max_seq_length=9),
                model=FakeModel(), tokenizer=FakeTokenizer(),
            )


if __name__ == "__main__":
    unittest.main()
