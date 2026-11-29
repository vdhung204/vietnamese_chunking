"""Evaluate the frozen natural-relation pilot and audit annotated sentence gaps."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from evaluation.review_benchmark import DEFAULT_CONFIG, BUDGETS, _prime_sentences, _write_json
from evaluation.review_datasets import BENCHMARK, read_json, sha256
from evaluation.trace_risk_penalty import trace_document

from boundary import create_candidate_boundaries
from chunking_config import ChunkingConfig
from dependency_rules import dependency_risk
from encoder import EncoderConfig, SentenceEncoder
from evaluation.compare_rag import _chunker_list, compare_rag, write_results
from evaluation.evaluate_retrieval import ContextBudgetTokenizer, validate_benchmark
from rag.embedder import SharedEmbedder
from semantic_similarity import configure_encoder
from sentence_splitter import split_sentence_spans


CORPUS = BENCHMARK / "natural_relations"


def load_corpus(splitter):
    documents = read_json(CORPUS / "documents.json")
    relations = read_json(CORPUS / "relations.json")
    by_id = {doc["id"]: doc for doc in documents}
    sentences = {doc["id"]: split_sentence_spans(doc["text"], splitter) for doc in documents}
    questions = []
    seen = set()
    for sample in relations:
        doc = by_id[sample["document_id"]]
        spans = sample["evidence_spans"]
        left, right = spans
        valid = (sample["id"] not in seen and sample["source_url"] == doc["source_url"]
                 and 0 <= left[0] < left[1] <= right[0] < right[1] <= len(doc["text"])
                 and [doc["text"][a:b] for a, b in spans] == sample["evidence_text"])
        if not valid:
            raise ValueError(f"Invalid evidence or source for {sample['id']}")
        seen.add(sample["id"])
        units = sentences[doc["id"]]
        indexes = [next(i for i, unit in enumerate(units) if unit.start <= a < b <= unit.end)
                   for a, b in spans]
        li, ri = indexes
        expected_gap = {"left_end": units[li].end, "right_start": units[ri].start}
        expected = ("same_sentence", None) if li == ri else ("cross_sentence", expected_gap)
        if (sample["layout"], sample["relation_boundary"]) != expected:
            raise ValueError(f"Invalid sentence layout for {sample['id']}")
        if sample["label"] == "positive":
            questions.append(sample | {"gold_evidence": doc["text"][left[0]:right[1]]})
        elif sample["label"] != "negative" or not sample["negative_reason"]:
            raise ValueError(f"Invalid negative label for {sample['id']}")
    validate_benchmark(documents, questions)
    return documents, relations, questions, sentences


def relation_diagnostics(documents, relations, sentences, config, encoder):
    traces = {doc["id"]: trace_document(doc["text"], config, encoder) for doc in documents}
    rows = []
    for sample in relations:
        doc_id = sample["document_id"]
        units = sentences[doc_id]
        original = create_candidate_boundaries([unit.text for unit in units],
                                               encoder.content_token_count)
        gap = sample["relation_boundary"]
        positions = [i for i, unit in enumerate(units[:-1])
                     if gap and gap["left_end"] <= unit.end <= gap["right_start"]]
        risk_at_gap = any(dependency_risk(original[i].left_sentence, original[i].right_sentence)
                          for i in positions)
        trace = traces[doc_id]
        left, right = sample["evidence_spans"]
        row = {"id": sample["id"], "document_id": doc_id, "label": sample["label"],
               "layout": sample["layout"], "rule_hit_at_gap": risk_at_gap if gap else None,
               "underthesea_candidate_boundaries_in_gap": [units[i].end for i in positions],
               "risk_applied_at_gap": any(
                   gap and gap["left_end"] <= candidate["source_boundary"] <= gap["right_start"]
                   and candidate["R_applied"]
                   for step in trace["steps"] for candidate in step["candidates"]
               )}
        for suffix in ("0", "0_6"):
            cuts = [end for end in trace[f"core_ends_gamma_{suffix}"][:-1]
                    if left[1] <= end <= right[0]]
            row[f"cuts_between_spans_gamma_{suffix}"] = cuts
        rows.append(row)
    return {
        "rows": rows, "documents": traces,
        "changed_cut_documents": [doc for doc, trace in traces.items()
                                  if trace["core_ends_gamma_0"] != trace["core_ends_gamma_0_6"]],
        "effects": dict(Counter(step["effect"] for trace in traces.values() for step in trace["steps"])),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")

    import torch
    torch.set_num_threads(5)
    saved = read_json(DEFAULT_CONFIG)
    model = saved["encoder"]
    config = ChunkingConfig(**saved["chunking"], risk_weight=0.6)
    documents, relations, questions, sentences = load_corpus(config.sentence_splitter)
    encoder = SentenceEncoder(EncoderConfig(
        model_name=model["model_name"], revision=model["revision"], device="cpu",
        batch_size=16, cache_size=20000, overflow_policy="pool",
    ))
    configure_encoder(encoder)
    _prime_sentences(documents, encoder, config.sentence_splitter)
    tokenizer = ContextBudgetTokenizer.from_pretrained(model["model_name"], model["revision"])
    methods = _chunker_list(("proposed", "proposed-no-r"), config, encoder, None)
    report = compare_rag(documents, questions, SharedEmbedder(encoder=encoder), methods,
                         budget_tokenizer=tokenizer, budgets=BUDGETS,
                         budget_policies=("stop_before_overflow", "skip_overflow"),
                         compact_evidence=True)
    if encoder.statistics()["actual_truncation_count"]:
        raise ValueError("Natural relation review truncated encoder inputs")
    if any(chunk["source_start"] is None for result in report["results"] for chunk in result["chunks"]):
        raise ValueError("Natural relation review has unaligned chunks")
    report["configuration"]["chunking"] = asdict(config)
    report["question_evidence"] = questions
    report["dataset"] = {
        "documents": len(documents), "questions": len(questions),
        "negative_pairs": len(relations) - len(questions),
        "source_sha256": {name: sha256(CORPUS / name) for name in ("documents.json", "relations.json")},
        "config_sha256": sha256(DEFAULT_CONFIG),
    }
    diagnostics = relation_diagnostics(documents, relations, sentences, config, encoder)
    write_results(report, args.output_dir, compress_details=True)
    _write_json(args.output_dir / "boundary_diagnostics.json", diagnostics)


if __name__ == "__main__":
    main()
