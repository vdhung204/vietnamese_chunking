from pathlib import Path
import sys
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from evaluation.evaluate_retrieval import (
    ContextBudgetTokenizer,
    evaluate_context_budgets,
    select_context,
)


class WordTokenizer:
    def encode(self, text, add_special_tokens=True):
        tokens = text.split()
        return (["<s>", *tokens, "</s>"] if add_special_tokens else tokens)

    @staticmethod
    def decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False):
        return " ".join(tokens)


class ContextBudgetTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = ContextBudgetTokenizer(WordTokenizer(), "fixed-test-tokenizer")

    def test_primary_policy_stops_before_first_overflow_on_full_ranking(self):
        ranking = [
            dict(chunk_id="a", document_id="d", text="A B"),
            dict(chunk_id="b", document_id="d", text="C D"),
            dict(chunk_id="c", document_id="d", text="E"),
        ]
        selected, context, tokens = select_context(ranking, 5, self.tokenizer)
        self.assertEqual([chunk["chunk_id"] for chunk in selected], ["a"])
        self.assertEqual(context, "A B")
        self.assertEqual(tokens, 4)

    def test_budget_counts_full_text_with_an_inherited_backend_truncation(self):
        backend = Tokenizer(WordLevel({"[UNK]": 0, "token": 1}, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        backend.enable_truncation(max_length=128)
        wrapper = type("TokenizerWrapper", (), {"backend_tokenizer": backend})()
        budget_tokenizer = ContextBudgetTokenizer(wrapper, "regression-tokenizer")
        text = "token " * 500
        self.assertEqual(budget_tokenizer.count(text), 500)
        self.assertEqual(len(backend.encode(text).ids), 128)
        ranking = [dict(chunk_id="long", text=text), dict(chunk_id="short", text="token")]
        selected, _, used = select_context(ranking, 400, budget_tokenizer, "skip_overflow")
        self.assertEqual([chunk["chunk_id"] for chunk in selected], ["short"])
        self.assertEqual(used, 1)

    def test_secondary_skip_and_truncate_policies_are_separate(self):
        ranking = [
            dict(chunk_id="a", document_id="d", text="A B"),
            dict(chunk_id="large", document_id="d", text="C D E F"),
            dict(chunk_id="small", document_id="d", text="G"),
        ]
        skipped, _, _ = select_context(ranking, 5, self.tokenizer, "skip_overflow")
        self.assertEqual([chunk["chunk_id"] for chunk in skipped], ["a", "small"])
        truncated, context, tokens = select_context(ranking, 5, self.tokenizer, "truncate_last_chunk")
        self.assertEqual(tokens, 5)
        self.assertTrue(truncated[-1]["truncated_for_context_budget"])
        self.assertEqual(context, "A B\n\nC")

    def test_multi_chunk_evidence_coverage_is_distinct_from_single_chunk_recall(self):
        question = dict(id="q", document_id="d", question="Q",
                        gold_evidence="Alpha beta", evidence_start=0, evidence_end=10)
        chunks = [
            dict(chunk_id="a", document_id="d", text="Alpha", source_start=0, source_end=5),
            dict(chunk_id="b", document_id="d", text="beta", source_start=6, source_end=10),
        ]
        documents = [dict(id="d", text="Alpha beta gamma.")]
        result = evaluate_context_budgets(
            [question], [chunks], chunks, self.tokenizer, budgets=(8,), documents=documents
        )[0]
        self.assertEqual(result["evidence_recall_single_chunk"], 0.0)
        self.assertEqual(result["complete_evidence_coverage_rate"], 1.0)
        self.assertEqual(result["multi_chunk_evidence_coverage_rate"], 1.0)

    def test_budget_selection_does_not_require_gold_labels(self):
        ranking = [dict(chunk_id="a", document_id="d", text="plain context")]
        selected, _, _ = select_context(ranking, 8, self.tokenizer)
        self.assertEqual(len(selected), 1)

    def test_budget_evaluation_uses_full_ranking_beyond_top_five(self):
        evidence = "Gold evidence."
        question = dict(id="q", document_id="d", question="Q?",
                        gold_evidence=evidence, evidence_start=0,
                        evidence_end=len(evidence))
        ranking = [dict(chunk_id=f"{i}", document_id="d", text=f"plain {i}")
                   for i in range(5)]
        ranking.append(dict(chunk_id="sixth", document_id="d", text=evidence,
                            source_start=0, source_end=len(evidence)))
        result = evaluate_context_budgets(
            [question], [ranking], ranking, self.tokenizer, budgets=(100,),
            documents=[dict(id="d", text=evidence)],
        )[0]
        self.assertEqual(result["evidence_recall_single_chunk"], 1.0)
        self.assertEqual(result["average_retrieved_chunks"], 6.0)
        self.assertEqual(result["details"][0]["first_evidence_rank"], 6)

    def test_disjoint_labeled_clauses_require_both_spans(self):
        text = "Nếu trời mưa. Giữa hai câu. Thì nghỉ học."
        right = text.index("Thì")
        question = dict(id="q", document_id="d", question="Q?",
                        evidence_spans=[[0, 13], [right, len(text)]])
        chunks = [
            dict(chunk_id="a", document_id="d", text=text[:13], source_start=0, source_end=13),
            dict(chunk_id="b", document_id="d", text=text[right:],
                 source_start=right, source_end=len(text)),
        ]
        result = evaluate_context_budgets([question], [chunks], chunks, self.tokenizer,
                                          budgets=(20,), documents=[dict(id="d", text=text)])[0]
        self.assertEqual(result["evidence_recall_single_chunk"], 0.0)
        self.assertEqual(result["multi_chunk_evidence_coverage_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
