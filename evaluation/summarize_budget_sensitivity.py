"""Verify matched-policy runs and compute paired source-document bootstrap intervals."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from evaluation.review_benchmark import ROOT, _write_json
from evaluation.review_datasets import MLQA_MEMBER, MLQA_SHA256, XQUAD, read_json, sha256
from evaluation.evaluate_retrieval import ContextBudgetTokenizer


ARCHIVE = ROOT / "evaluation/results/review_512_20261129"
HELDOUT = ROOT / "evaluation/results/review_mlqa_heldout_20261129"
POLICIES = ("stop_before_overflow", "skip_overflow")
METRICS = ("evidence_recall_single_chunk", "complete_evidence_coverage")


def read_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def mlqa_groups(path):
    import hashlib
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            payload = archive.read(MLQA_MEMBER)
    else:
        payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MLQA_SHA256:
        raise ValueError("Unexpected MLQA source SHA-256")
    groups = {}
    for article in json.loads(payload)["data"]:
        for paragraph in article["paragraphs"]:
            for question in paragraph["qas"]:
                if question["id"] in groups:
                    raise ValueError("Duplicate MLQA question ID")
                groups[question["id"]] = article["title"]
    return groups


def check_reproduction(current, archived, archive_protocol, protocol):
    for key in ("chunking", "matched_length_calibration", "budgets", "budget_tokenizer",
                "budget_tokenizer_revision", "threads", "dependencies", "python"):
        if protocol[key] != archive_protocol[key]:
            raise ValueError(f"Run setting differs from archive: {key}")
    for key in ("model_name", "revision", "batch_size", "device", "cache_size",
                "actual_max_seq_length", "overflow_policy", "prefixes"):
        if protocol["encoder"][key] != archive_protocol["encoder"][key]:
            raise ValueError(f"Encoder setting differs from archive: {key}")
    for key in ("dataset", "question_evidence"):
        if current[key] != archived[key]:
            raise ValueError(f"Run input differs from archive: {key}")
    if current["configuration"]["encoder"]["runtime_statistics"]["actual_truncation_count"]:
        raise ValueError("Encoder truncation in follow-up")
    for actual, original in zip(current["results"], archived["results"], strict=True):
        if actual["method"] != original["method"] or actual["chunks"] != original["chunks"]:
            raise ValueError(f"Chunk drift in {actual['method']}")
        for new_q, old_q in zip(actual["details"], original["details"], strict=True):
            if new_q["question_id"] != old_q["question_id"]:
                raise ValueError("Different question order")
            for new_hit, old_hit in zip(new_q["retrieved"], old_q["retrieved"], strict=True):
                if (new_hit["chunk_id"], new_hit["rank"]) != (old_hit["chunk_id"], old_hit["rank"]):
                    raise ValueError(f"Top-five ranking drift in {actual['method']}/{new_q['question_id']}")
                if not isclose(new_hit["score"], old_hit["score"], rel_tol=1e-5, abs_tol=1e-6):
                    raise ValueError(f"Score drift in {actual['method']}/{new_q['question_id']}")
        for row in (r for r in current["context_budget_results"] if r["method"] == actual["method"]):
            if row["policy"] == POLICIES[0]:
                old = next(r for r in archived["context_budget_results"]
                           if (r["method"], r["budget"]) == (actual["method"], row["budget"]))
                if row != old:
                    raise ValueError(f"Stop policy differs for {actual['method']}/{row['budget']}")


class SourceBootstrap:
    def __init__(self, question_ids, sources, repetitions, seed):
        self.ids = sorted(question_ids)
        groups = defaultdict(list)
        for index, qid in enumerate(self.ids):
            groups[sources[qid]].append(index)
        self.groups = [groups[key] for key in sorted(groups)]
        self.draws = np.random.default_rng(seed).integers(
            0, len(self.groups), size=(repetitions, len(self.groups))
        )
        self.denominator = np.array([len(group) for group in self.groups])[self.draws].sum(axis=1)

    def array(self, details, field):
        records = {row["question_id"]: row[field] for row in details}
        if records.keys() != set(self.ids) or len(details) != len(self.ids):
            raise ValueError(f"Missing or duplicate questions for {field}")
        if any(value is None for value in records.values()):
            raise ValueError(f"Missing evidence labels for {field}")
        return np.array([records[qid] for qid in self.ids], dtype=float)

    def compare(self, first, second):
        diff = first - second
        group_sums = np.array([diff[group].sum() for group in self.groups])
        samples = group_sums[self.draws].sum(axis=1) / self.denominator
        lo, hi = np.quantile(samples, [0.025, 0.975])
        return {
            "proposed": float(first.mean()), "baseline": float(second.mean()),
            "delta": float(diff.mean()), "ci95_low": float(lo), "ci95_high": float(hi),
            "only_proposed_hits": int((diff > 0).sum()), "only_baseline_hits": int((diff < 0).sum()),
        }


def summarize_view(view, report, sources, tokenizer, repetitions, seed):
    labels = report["question_evidence"]
    bootstrap = SourceBootstrap([q["id"] for q in labels], sources, repetitions, seed)
    comparisons, sensitivity = [], []
    base = {"view": view, "questions": len(bootstrap.ids), "source_documents": len(bootstrap.groups)}
    methods = {result["method"]: result for result in report["results"]}

    def record_comparisons(values, metric, policy, budget):
        best = max(array.mean() for name, array in values.items() if name != "Proposed")
        for name, array in values.items():
            if name == "Proposed":
                continue
            comparisons.append(base | {
                "metric": metric, "policy": policy, "budget": budget, "baseline_method": name,
                "highest_baseline": bool(array.mean() == best),
                **bootstrap.compare(values["Proposed"], array),
            })

    if view != "stress":
        values = {name: bootstrap.array(result["details"], "hit_at_5")
                  for name, result in methods.items()}
        record_comparisons(values, "recall_at_5", "unbudgeted", None)
    budget_rows = {(row["method"], row["policy"], row["budget"]): row
                   for row in report["context_budget_results"]}
    budgets = sorted({row["budget"] for row in budget_rows.values()})
    for budget in budgets:
        for policy in POLICIES:
            rows = {name: budget_rows[name, policy, budget] for name in methods}
            for metric in METRICS:
                values = {name: bootstrap.array(row["details"], metric) for name, row in rows.items()}
                if view != "stress":
                    record_comparisons(values, metric, policy, budget)
        for name, method in methods.items():
            stop, skip = (budget_rows[name, policy, budget] for policy in POLICIES)
            chunks = {c["chunk_id"]: c for c in method["chunks"]}
            costs = {cid: tokenizer.count(chunk["text"]) for cid, chunk in chunks.items()}
            unchanged = ("evidence_recall_single_chunk", "complete_evidence_coverage")
            for first, second in zip(stop["details"], skip["details"], strict=True):
                if (first["question_id"] != second["question_id"]
                        or second["selected_chunk_ids"][:first["selected_chunk_count"]]
                        != first["selected_chunk_ids"]
                        or any(first[field] and not second[field] for field in unchanged)):
                    raise ValueError(f"Skip did not preserve the stop prefix for {view}/{name}/{budget}")
            sensitivity.append(base | {
                "method": name, "budget": budget,
                "minimum_standalone_context_tokens": min(costs.values()),
                "maximum_standalone_context_tokens": max(costs.values()),
                "corpus_chunks_fitting_alone": sum(cost <= budget for cost in costs.values()),
                "first_chunk_over_budget_questions": sum(
                    costs[q["retrieved"][0]["chunk_id"]] > budget for q in method["details"]
                ),
                **{f"{short}_{key}": row[key] for short, row in (("stop", stop), ("skip", skip))
                   for key in ("evidence_recall_single_chunk", "complete_evidence_coverage_rate",
                               "mean_actual_context_tokens", "hits_past_five")},
                "stop_empty_contexts": sum(not d["selected_chunk_ids"] for d in stop["details"]),
                "skip_empty_contexts": sum(not d["selected_chunk_ids"] for d in skip["details"]),
                "stop_single_chunk_hits": sum(d["evidence_recall_single_chunk"] for d in stop["details"]),
                "skip_single_chunk_hits": sum(d["evidence_recall_single_chunk"] for d in skip["details"]),
            })
    return comparisons, sensitivity


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def risk_rows(trace, expected):
    for suffix, method in (("0", "Proposed without R"), ("0_6", "Proposed")):
        observed = {doc["document_id"]: doc[f"core_ends_gamma_{suffix}"] for doc in trace["documents"]}
        if observed != expected[method]:
            raise ValueError(f"Risk trace does not reproduce archive cuts for {method}")
    rows = []
    for doc in trace["documents"]:
        for number, step in enumerate(doc["steps"], 1):
            candidates = step["candidates"]
            for candidate in candidates:
                for suffix, gamma in (("0", 0.0), ("0_6", 0.6)):
                    value = candidate[f"final_gamma_{suffix}"]
                    if candidate["valid_size_range"]:
                        expected_score = (0.5 * candidate["semantic_score"] + 0.3 * candidate["size_score"]
                                          - gamma * candidate["R"])
                        if not isclose(value, expected_score, abs_tol=1e-12):
                            raise ValueError("Risk trace formula disagrees with scorer")
                    elif value != "-inf":
                        raise ValueError("Candidate outside the range has a finite score")
                rows.append({
                    "document_id": doc["document_id"], "layout": doc["layout"], "family": doc["family"],
                    "step": number, "source_cursor": step["source_cursor"],
                    "remaining_tokens": step["remaining_tokens"], "branch": step["branch"],
                    "effect": step["effect"],
                    "decision_core_end_gamma_0": step["decisions"][0]["core_end"],
                    "decision_core_end_gamma_0_6": step["decisions"][1]["core_end"],
                    **candidate,
                })
            if step["branch"] == "weighted_argmax":
                valid = [c for c in candidates if c["valid_size_range"]]
                for index, suffix in enumerate(("0", "0_6")):
                    winner = max(valid, key=lambda row: row[f"final_gamma_{suffix}"]) if valid else None
                    expected_cut = winner["after_sentence_1based"] if winner else None
                    if expected_cut != step["decisions"][index]["cut_after_sentence_1based"]:
                        raise ValueError("Risk trace does not match weighted argmax")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mlqa-zip", type=Path, required=True)
    parser.add_argument("--main-name", default="main")
    parser.add_argument("--heldout-name", default="heldout")
    args = parser.parse_args()
    repetitions, seed = 5000, 2026
    sources_mlqa = mlqa_groups(args.mlqa_zip)
    protocol = read_json(args.run_dir / args.main_name / "protocol.json")
    tokenizer = ContextBudgetTokenizer.from_pretrained(
        protocol["budget_tokenizer"], protocol["budget_tokenizer_revision"]
    )
    pairs, sensitivity, verification = [], [], {}
    archived_files_checked = {}
    for directory in (ARCHIVE, HELDOUT):
        recorded = read_json(directory / "verification.json")["artifact_sha256"]
        for name, digest in recorded.items():
            if sha256(directory / name) != digest:
                raise ValueError(f"Archived evidence checksum differs: {directory / name}")
        archived_files_checked[directory.name] = len(recorded)
    mlqa_source_groups = {}
    for view in ("article", "paragraph", "mlqa", "mlqa_heldout", "stress"):
        original_dir, run_dir, folder = ((HELDOUT, args.run_dir / args.heldout_name, "mlqa")
                                         if view == "mlqa_heldout" else
                                         (ARCHIVE, args.run_dir / args.main_name, view))
        protocol_path, archived_path = (original_dir / "protocol.json",
                                        original_dir / folder / "rag_comparison.json.gz")
        current_path = run_dir / folder / "rag_comparison.json.gz"
        report = read_report(current_path)
        run_protocol = read_json(run_dir / "protocol.json")
        check_reproduction(report, read_report(archived_path), read_json(protocol_path), run_protocol)
        verification[view] = {
            "archive": archived_path.relative_to(ROOT).as_posix(),
            "archive_sha256": sha256(archived_path), "followup_sha256": sha256(current_path),
            "matches": ["settings and prepared inputs", "chunks and source spans",
                        "top-five ranking IDs and scores", "all saved stop contexts and metrics"],
            "reference_count_questions": report["configuration"].get("budget_reference_question_ids", []),
        }
        if view in ("article", "paragraph"):
            sources = {q["id"]: q["article_id"]
                       for q in read_json(XQUAD / view / "test/questions.json")}
        elif view.startswith("mlqa"):
            sources = sources_mlqa
            context_titles = defaultdict(set)
            for question in report["question_evidence"]:
                context_titles[question["document_id"]].add(sources[question["id"]])
            if any(len(titles) != 1 for titles in context_titles.values()):
                raise ValueError(f"MLQA context is assigned multiple source titles: {view}")
            mlqa_source_groups[view] = set.union(*context_titles.values())
        else:
            sources = {q["id"]: q["document_id"] for q in report["question_evidence"]}
        comparison, change = summarize_view(view, report, sources, tokenizer, repetitions, seed)
        pairs.extend(comparison)
        sensitivity.extend(change)
    trace = read_json(args.run_dir / "risk_trace.json")
    expected = read_json(ARCHIVE / "stress/ablation.json")["document_cut_ends"]
    candidates = risk_rows(trace, expected)
    write_csv(args.run_dir / "budget_sensitivity.csv", sensitivity)
    write_csv(args.run_dir / "paired_source_bootstrap.csv", pairs)
    write_csv(args.run_dir / "risk_candidates.csv", candidates)
    _write_json(args.run_dir / "reproduction.json", {
        "views": verification,
        "archived_files_matching_saved_sha256": archived_files_checked,
        "mlqa_source_titles_shared_between_slices": len(set.intersection(*mlqa_source_groups.values())),
        "risk_trace_matches_archive_core_ends_both_gammas": True,
        "bootstrap": {
            "repetitions": repetitions, "seed": seed, "confidence_level": 0.95,
            "unit": "Source article ID for XQuAD; original article title for MLQA",
            "estimator": "micro mean of paired per-question differences, percentile limits",
            "interpretation": "All comparison intervals are unadjusted and descriptive. "
                              "Highest baseline is flagged within each observed metric, budget and policy.",
        },
    })


if __name__ == "__main__":
    main()
