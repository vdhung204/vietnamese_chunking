"""Run the upgraded retrieval benchmarks and save auditable per-question evidence."""

import argparse
from dataclasses import asdict
from datetime import datetime
from functools import partial
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from baseline_chunker import fixed_size_matched_length
from chunking_config import ChunkingConfig
from encoder import EncoderConfig, SentenceEncoder
from evaluation.compare_rag import (
    _chunker_list, _git_commit, compare_rag, write_results,
)
from evaluation.evaluate_retrieval import ContextBudgetTokenizer
from evaluation.review_budget_tokenizer import ReviewBudgetTokenizer
from evaluation.review_datasets import XQUAD, from_mlqa, from_stress, from_xquad, read_json, sha256
from rag.embedder import SharedEmbedder
from semantic_chunker import semantic_chunk
from semantic_similarity import configure_encoder
from sentence_splitter import split_sentences


DEFAULT_CONFIG = ROOT / "evaluation/configs/review_e5_small_underthesea.json"
FINAL_CONFIG = ROOT / "evaluation/configs/final_e5_small_underthesea.json"
DEV = XQUAD / "paragraph/dev/documents.json"
METHODS = ("proposed", "maxmin", "maxmin-capped", "fixed180", "matched", "paragraph")
BUDGETS = (400, 800)
ABLATIONS = {
    "No Semantic Score": {"scoring_weights": (0.0, 0.3)},
    "No Size Score": {"scoring_weights": (0.5, 0.0)},
    "Fixed Overlap 1": {"fixed_overlap": 1},
    "Fixed Overlap 2": {"fixed_overlap": 2},
    "No Overlap": {"fixed_overlap": 0},
}


def _prime_sentences(documents, encoder, splitter):
    sentences = dict.fromkeys(
        sentence for doc in documents for sentence in split_sentences(doc["text"], splitter)
    )
    encoder.encode_similarities(list(sentences))


def match_length(dev, config, encoder):
    """Minimize the difference in achieved mean chunk length using dev alone."""
    count = encoder.content_token_count
    proposed_lengths = [count(chunk) for doc in dev
                        for chunk in semantic_chunk(doc["text"], config, encoder)]
    desired = sum(proposed_lengths) / len(proposed_lengths)
    center = round(desired)
    measurements = {}

    def measure(target):
        if target not in measurements:
            lengths = [
                count(chunk)
                for doc in dev
                for chunk in fixed_size_matched_length(
                    doc["text"], target, splitter=config.sentence_splitter, encoder=encoder
                )
            ]
            measurements[target] = sum(lengths) / len(lengths)

    # Explore larger targets too. Sentence packing and overlap can make the
    # achieved mean substantially shorter than the configured target.
    for target in range(max(1, center - 24), 2 * center + 25, 12):
        measure(target)
    best = min(measurements, key=lambda target: (abs(measurements[target] - desired), target))
    for target in range(max(1, best - 11), best + 12):
        measure(target)
    best = min(measurements, key=lambda target: (abs(measurements[target] - desired), target))
    return {
        "target": best, "proposed_mean_dev_tokens": desired, "matched_mean_dev_tokens": measurements[best],
        "dev_sha256": sha256(DEV), "candidate_target_to_mean": measurements,
    }


def matched_length_calibration(saved, dev, config, encoder):
    frozen = saved.get("frozen_matched_length")
    if frozen is None:
        return match_length(dev, config, encoder)
    path = ROOT / frozen["reference_protocol"]
    if sha256(path) != frozen["reference_sha256"]:
        raise ValueError("Frozen matched-length protocol checksum differs")
    calibration = read_json(path)["matched_length_calibration"]
    if calibration["target"] != frozen["target"] or calibration["dev_sha256"] != sha256(DEV):
        raise ValueError("Frozen matched-length target or development corpus differs")
    return calibration


def _input_digest(rows):
    payload = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _stress_summary(report, questions):
    documents = {q["document_id"] for q in questions}
    results = report["results"]
    core_ends = [
        {doc: [c["core_end"] for c in result["chunks"] if c["document_id"] == doc]
         for doc in sorted(documents)}
        for result in results
    ]
    groups = {"all": {q["id"] for q in questions}}
    for field in ("family", "layout"):
        for value in sorted({q[field] for q in questions}):
            groups[value] = {q["id"] for q in questions if q[field] == value}
    return {
        "weights": {"with_R": 0.6, "without_R": 0.0},
        "document_cut_ends": dict(zip((result["method"] for result in results), core_ends)),
        "documents_with_changed_cuts": [doc for doc in sorted(documents)
                                       if core_ends[0][doc] != core_ends[1][doc]],
        "groups": [
            {
                "method": row["method"], "budget": row["budget"], "group": group,
                "questions": len(ids),
                "single_chunk_hits": sum(item["evidence_recall_single_chunk"] for item in row["details"]
                                         if item["question_id"] in ids),
                "all_spans_hits": sum(item["complete_evidence_coverage"] is True for item in row["details"]
                                      if item["question_id"] in ids),
            }
            for row in report["context_budget_results"]
            for group, ids in groups.items()
        ],
    }


def _write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunking-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mlqa-zip", type=Path, help="Official MLQA v1 archive or its Vietnamese test JSON")
    parser.add_argument("--mlqa-contexts", type=int, default=1000, help="Set 0 for the entire eligible remainder")
    parser.add_argument("--mlqa-skip", type=int, default=300)
    parser.add_argument("--views", nargs="+", choices=("stress", "paragraph", "article", "mlqa"),
                        default=("stress", "paragraph", "article", "mlqa"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--budget-policy", choices=("stop_before_overflow", "skip_overflow"),
                        default="stop_before_overflow")
    parser.add_argument("--compare-budget-policies", action="store_true",
                        help="Evaluate stop and skip on the same complete rankings")
    parser.add_argument("--reference-budget-count", action="store_true",
                        help="Tokenize every trial as one joined string without the pinned review shortcut")
    parser.add_argument("--ablations", action="store_true",
                        help="Add the five single-component variants to the benchmark")
    args = parser.parse_args()
    policies = (("stop_before_overflow", "skip_overflow") if args.compare_budget_policies
                else (args.budget_policy,))
    if len(set(args.views)) != len(args.views):
        parser.error("Each requested view must be unique")
    if "mlqa" in args.views and args.mlqa_zip is None:
        parser.error("--mlqa-zip is required when evaluating MLQA")
    if min(args.mlqa_contexts, args.mlqa_skip) < 0 or args.threads < 1:
        parser.error("Invalid MLQA sample limits or thread count")
    if args.output_dir.exists():
        parser.error(f"Choose a new output directory to preserve existing results: {args.output_dir}")

    import torch
    torch.set_num_threads(args.threads)
    saved = read_json(args.chunking_config)
    config = ChunkingConfig(**({"risk_weight": 0.6} | saved["chunking"]))
    if args.ablations and (config.risk_weight != 0.0 or "stress" in args.views):
        parser.error("--ablations requires an explicit zero-risk configuration and retrieval views")
    if "stress" in args.views and config.risk_weight != 0.6:
        parser.error("The historical stress comparison requires risk_weight=0.6")
    if (config.length_unit, config.sentence_splitter) != ("encoder_tokens", "underthesea"):
        parser.error("The review requires a dev-calibrated encoder-token / underthesea config")
    model = saved["encoder"]
    encoder = SentenceEncoder(EncoderConfig(
        model_name=model["model_name"], revision=model["revision"],
        device=args.device, batch_size=args.batch_size, cache_size=20000, overflow_policy="pool",
    ))
    if encoder.max_seq_length < 512:
        parser.error("The review requires an encoder with a window of at least 512 tokens")
    configure_encoder(encoder)
    embedder = SharedEmbedder(encoder=encoder)
    reference = ContextBudgetTokenizer.from_pretrained(model["model_name"], model["revision"])
    budget_tokenizer = (reference if args.reference_budget_count else
                        ReviewBudgetTokenizer(reference.tokenizer, reference.name))
    use_shortcut = getattr(budget_tokenizer, "additive", False)

    print("Preparing matched-length baseline from the XQuAD dev protocol", flush=True)
    dev = read_json(DEV)
    _prime_sentences(dev, encoder, config.sentence_splitter)
    calibration = matched_length_calibration(saved, dev, config, encoder)
    print(f"Matched target={calibration['target']} tokens", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    source_files = [
        Path(__file__), ROOT / "evaluation/review_datasets.py", ROOT / "evaluation/compare_rag.py",
        ROOT / "evaluation/evaluate_retrieval.py", ROOT / "evaluation/review_budget_tokenizer.py",
        *(path for path in (ROOT / "src").rglob("*.py")),
        ROOT / "baselines/maxmin_semantic_chunker.py",
    ]
    _write_json(args.output_dir / "protocol.json", {
        "created_at": datetime.now().astimezone().isoformat(), "git_head": _git_commit(),
        "code_sha256": {path.relative_to(ROOT).as_posix(): sha256(path) for path in sorted(source_files)},
        "config_file": args.chunking_config.name, "config_sha256": sha256(args.chunking_config),
        "chunking": asdict(config), "matched_length_calibration": calibration,
        "frozen_matched_length": saved.get("frozen_matched_length"),
        "proposed_components": {
            "semantic_weight": 0.5, "size_weight": 0.3,
            "risk_weight": config.risk_weight, "fixed_overlap": None,
        },
        "ablations": ABLATIONS if args.ablations else {},
        "encoder": encoder.provenance(), "threads": args.threads, "python": platform.python_version(),
        "dependencies": {name: importlib.metadata.version(name) for name in
                         ("underthesea", "sentence-transformers", "transformers", "torch", "numpy", "scikit-learn")},
        "budgets": BUDGETS, "budget_tokenizer": model["model_name"],
        "budget_tokenizer_revision": model["revision"], "policy": policies[0], "policies": policies,
        "context_cost": "Untruncated token count of joined selected chunks, including separators and special tokens",
        "budget_counter": {
            "additive_shortcut": use_shortcut,
            "reference_check": "first, middle and last question per method, both budgets and policies"
                               if use_shortcut else "full joined tokenization for every trial",
            "tokenizers": importlib.metadata.version("tokenizers"),
        },
        "views": args.views,
    })
    for view in args.views:
        print(f"Preparing {view}", flush=True)
        if view == "stress":
            documents, questions, source = from_stress()
            methods = ("proposed", "proposed-no-r")
        elif view == "mlqa":
            documents, questions, source = from_mlqa(args.mlqa_zip, args.mlqa_contexts, args.mlqa_skip)
            methods = METHODS
        else:
            documents, questions, source = from_xquad(view)
            methods = METHODS
        _prime_sentences(documents, encoder, config.sentence_splitter)
        print(f"Running {view}: {len(documents)} documents, {len(questions)} questions", flush=True)
        chunkers = _chunker_list(methods, config, encoder, calibration["target"])
        if args.ablations:
            chunkers.extend((name, partial(semantic_chunk, config=config, encoder=encoder, **overrides))
                            for name, overrides in ABLATIONS.items())
        report = compare_rag(
            documents, questions, embedder, chunkers, budget_tokenizer=budget_tokenizer,
            budgets=BUDGETS, budget_policies=policies, compact_evidence=True,
            budget_reference=reference if use_shortcut else None,
        )
        for result in report["results"]:
            if result["encoder_overflow_statistics"]["actual_truncation_count"]:
                raise RuntimeError(f"Encoder truncated inputs in {view}/{result['method']}")
            missing = [chunk["chunk_id"] for chunk in result["chunks"] if chunk["source_start"] is None]
            if missing:
                raise RuntimeError(f"Cannot locate {view}/{result['method']} chunk spans: {missing[:5]}")
        if encoder.statistics()["actual_truncation_count"]:
            raise RuntimeError("Encoder truncated inputs during preprocessing or retrieval")
        report["configuration"].update(chunking=asdict(config), matched_target_size=calibration["target"])
        report["dataset"] = {
            "view": view, "documents": len(documents), "questions": len(questions), **source,
            "prepared_documents_sha256": _input_digest(documents),
            "prepared_questions_sha256": _input_digest(questions),
        }
        report["question_evidence"] = [
            {key: q[key] for key in ("id", "document_id", "evidence_start", "evidence_end",
                                    "evidence_spans", "family", "layout") if key in q}
            for q in questions
        ]
        output = args.output_dir / view
        write_results(report, output, compress_details=True)
        if view == "stress":
            _write_json(output / "ablation.json", _stress_summary(report, questions))
        for row in report["context_budget_results"]:
            print(f"{view} | {row['method']} | {row['budget']} | {row['policy']} | "
                  f"recall={row['evidence_recall_single_chunk']:.4f} | "
                  f"context={row['mean_actual_context_tokens']:.1f} | after top 5={row['hits_past_five']}",
                  flush=True)


if __name__ == "__main__":
    main()
