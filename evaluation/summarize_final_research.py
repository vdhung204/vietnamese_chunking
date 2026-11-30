"""Recount final metrics, compare frozen protocols and export paired intervals."""

import argparse
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path

from evaluation.review_benchmark import (
    ABLATIONS, BUDGETS, FINAL_CONFIG, ROOT, _input_digest, _write_json,
)
from evaluation.review_datasets import BENCHMARK, from_mlqa, from_xquad, read_json, sha256
from evaluation.summarize_budget_sensitivity import (
    ARCHIVE, HELDOUT, POLICIES, SourceBootstrap, mlqa_groups, read_report, write_csv,
)
from evaluation.verify_review_evidence import require, source_matches
from evaluation.evaluate_retrieval import ContextBudgetTokenizer, contains_evidence, evidence_covered_by_chunks
from sentence_splitter import split_sentences


PREVIOUS = ROOT / "evaluation/results/followup_20261130"
TOP_METRICS = {
    "recall_at_3": "hit_at_3",
    "recall_at_5": "hit_at_5",
    "mrr_at_5": "reciprocal_rank_at_5",
    "evidence_preservation_rate": "evidence_preserved",
}
METHODS_BASELINE = (
    "Max-Min", "Max-Min capped", "Fixed-size 180 + sentence overlap",
    "Fixed-size matched length", "Paragraph Chunking",
)
PROPOSED = "Proposed"


def check_protocol(protocol, prior):
    exact = ("matched_length_calibration", "budgets", "budget_tokenizer", "budget_tokenizer_revision",
             "context_cost", "budget_counter", "policies", "threads", "python", "dependencies")
    for key in exact:
        require(protocol[key] == prior[key], f"Run setting differs from 30 November review: {key}")
    for key in ("model_name", "revision", "batch_size", "device", "cache_size",
                "actual_max_seq_length", "overflow_policy", "prefixes"):
        require(protocol["encoder"][key] == prior["encoder"][key], f"Encoder setting differs: {key}")
    require(protocol["config_sha256"] == sha256(FINAL_CONFIG), "Final config checksum differs")
    require(protocol["chunking"] == prior["chunking"] | {"risk_weight": 0.0}, "Wrong final chunking protocol")
    require(protocol["proposed_components"] == {"semantic_weight": 0.5, "size_weight": 0.3,
                                                "risk_weight": 0.0, "fixed_overlap": None},
            "Wrong official score or overlap")
    require(protocol["ablations"] == {name: {key: list(value) if isinstance(value, tuple) else value
                                             for key, value in variant.items()}
                                      for name, variant in ABLATIONS.items()},
            "Wrong ablation overrides")
    require(all(source_matches(ROOT / name, digest) for name, digest in protocol["code_sha256"].items()),
            "Benchmark source files differ from recorded checksums")


def historic_checksums():
    checks = {}
    for directory, verifier in (
        (ARCHIVE, ARCHIVE / "verification.json"),
        (HELDOUT, HELDOUT / "verification.json"),
        (PREVIOUS / "main_checked", PREVIOUS / "main_verification.json"),
        (PREVIOUS / "heldout_matched", PREVIOUS / "heldout_matched_verification.json"),
    ):
        digests = read_json(verifier)["artifact_sha256"]
        for name, digest in digests.items():
            require(sha256(directory / name) == digest, f"Historical artifact SHA-256 differs: {directory / name}")
        checks[directory.relative_to(ROOT).as_posix()] = len(digests)
    return checks


def core_ends(method):
    ends = defaultdict(list)
    for chunk in method["chunks"]:
        ends[chunk["document_id"]].append(chunk["core_end"])
    return dict(ends)


def texts_by_document(method):
    texts = defaultdict(list)
    for chunk in method["chunks"]:
        texts[chunk["document_id"]].append(chunk["text"])
    return dict(texts)


def diagnostics(view, methods, tokenizer):
    proposed_ends = core_ends(methods[PROPOSED])
    proposed_texts = texts_by_document(methods[PROPOSED])
    special_tokens = tokenizer.count("")
    rows = []
    for name in (PROPOSED, *ABLATIONS):
        method = methods[name]
        ends = core_ends(method)
        changed_docs = sum(ends[doc] != cut for doc, cut in proposed_ends.items())
        if name.startswith("Fixed Overlap") or name == "No Overlap":
            require(not changed_docs, f"Overlap intervention changed core cuts: {view}/{name}")
        texts = texts_by_document(method)
        subsequent = [chunk for chunk in method["chunks"] if chunk["chunk_index"] > 0]
        counts = Counter(len(split_sentences(chunk["overlap_text"], "underthesea")) for chunk in subsequent)
        overlap_tokens = sum(tokenizer.count(chunk["overlap_text"]) - special_tokens
                             for chunk in subsequent if chunk["overlap_text"])
        rows.append({
            "view": view, "method": name, "documents_with_changed_core_ends_vs_proposed": changed_docs,
            "documents_with_changed_chunk_texts_vs_proposed": sum(texts[doc] != chunks
                                                                 for doc, chunks in proposed_texts.items()),
            "subsequent_chunks": len(subsequent), "overlap_0_sentences": counts[0],
            "overlap_1_sentence": counts[1], "overlap_2_sentences": counts[2],
            "overlap_more_than_2_retokenized_sentences": sum(n for size, n in counts.items() if size > 2),
            "mean_overlap_content_tokens_per_chunk": overlap_tokens / method["num_chunks"],
        })
    return rows


def recount_index_and_rankings(method, labels):
    """Recompute top-k and preservation from chunk text, offsets and saved top 5."""
    by_doc = defaultdict(list)
    by_id = {}
    for chunk in method["chunks"]:
        by_doc[chunk["document_id"]].append(chunk)
        by_id[chunk["chunk_id"]] = chunk
    for detail in method["details"]:
        question = detail | labels[detail["question_id"]]
        ranked = detail["retrieved"]
        expected_depth = min(5, len(by_id))
        require([item["rank"] for item in ranked] == list(range(1, expected_depth + 1))
                and len({item["chunk_id"] for item in ranked}) == expected_depth, "Invalid saved top-5 order")
        first = next((item["rank"] for item in ranked
                      if contains_evidence(by_id[item["chunk_id"]], question)), None)
        observed = {
            "hit_at_3": first is not None and first <= 3,
            "hit_at_5": first is not None,
            "reciprocal_rank_at_5": 1 / first if first else 0.0,
            "evidence_preserved": any(contains_evidence(chunk, question)
                                      for chunk in by_doc[question["document_id"]]),
        }
        require(all(detail[key] == value for key, value in observed.items()),
                f"Saved evidence mismatch for {method['method']}/{detail['question_id']}")
    return by_id, {detail["question_id"]: detail | labels[detail["question_id"]] for detail in method["details"]}


def recount_coverage(method, by_id, labels, documents):
    rows = {(row["budget"], row["policy"]): row for row in method["context_budget_results"]}
    require(set(rows) == {(budget, policy) for budget in BUDGETS for policy in POLICIES}, "Missing budget row")
    for budget in BUDGETS:
        stop, skip = (rows[budget, policy]["details"] for policy in POLICIES)
        for prefix, resumed in zip(stop, skip, strict=True):
            require(prefix["question_id"] == resumed["question_id"]
                    and resumed["selected_chunk_ids"][:prefix["selected_chunk_count"]]
                    == prefix["selected_chunk_ids"], f"Skip failed to preserve stop prefix for {method['method']}")
        for policy in POLICIES:
            row = rows[budget, policy]
            count = 0
            for detail in row["details"]:
                selected = [by_id[c] for c in detail["selected_chunk_ids"]]
                question = labels[detail["question_id"]]
                covered = evidence_covered_by_chunks(question, selected, documents)
                require(covered == detail["complete_evidence_coverage"],
                        f"Union coverage mismatch for {method['method']}/{detail['question_id']}")
                count += bool(covered)
            require(isclose(count / len(labels), row["complete_evidence_coverage_rate"]),
                    "Union coverage aggregate mismatch")


def method_rows(view, methods, count, source_count, query_embedding_time):
    for name, method in methods.items():
        comparison_type = ("proposed" if name == PROPOSED else "ablation" if name in ABLATIONS else "baseline")
        yield {
            "view": view, "method": name, "comparison_type": comparison_type,
            "documents": method["num_documents"], "questions": count, "source_articles": source_count,
            **{metric: method[metric] for metric in TOP_METRICS},
            "number_of_chunks": method["num_chunks"],
            "average_chunk_content_tokens": method["avg_chunk_complete_tokens"],
            "average_core_content_tokens": method["avg_chunk_core_tokens"],
            "average_chunk_encoder_input_tokens": method["avg_encoder_input_tokens"],
            "chunking_seconds": method["chunking_time"], "passage_embedding_seconds": method["embedding_time"],
            "indexing_seconds": method["indexing_time"], "retrieval_seconds": method["retrieval_time"],
            "budget_scoring_seconds": method["context_budget_time"],
            "processing_seconds": method["indexing_time"] + method["retrieval_time"] + method["context_budget_time"],
            "shared_query_embedding_seconds": query_embedding_time,
            "encoder_overflow_chunks": method["encoder_overflow_statistics"]["chunk_overflow_count"],
            "actual_truncation_count": method["encoder_overflow_statistics"]["actual_truncation_count"],
        }


def paired_intervals(view, methods, bootstrap):
    comparisons = []

    def add(metric, policy, budget, field, rows, aggregate):
        values = {name: bootstrap.array(row["details"], field) for name, row in rows.items()}
        for name, array in values.items():
            require(isclose(array.mean(), rows[name][aggregate], abs_tol=1e-12),
                    f"Bad aggregate: {view}/{name}/{metric}")
        best = max(values[name].mean() for name in METHODS_BASELINE)
        for name in (*METHODS_BASELINE, *ABLATIONS):
            stats = bootstrap.compare(values[PROPOSED], values[name])
            comparisons.append({
                "view": view, "metric": metric, "policy": policy, "budget": budget,
                "questions": len(bootstrap.ids), "source_articles": len(bootstrap.groups),
                "comparison_type": "ablation" if name in ABLATIONS else "baseline", "comparator": name,
                "highest_baseline": name in METHODS_BASELINE and values[name].mean() == best,
                "proposed": stats["proposed"], "comparator_score": stats["baseline"],
                "delta_proposed_minus_comparator": stats["delta"],
                "ci95_low": stats["ci95_low"], "ci95_high": stats["ci95_high"],
                "questions_proposed_higher": stats["only_proposed_hits"],
                "questions_comparator_higher": stats["only_baseline_hits"],
            })

    for metric, field in TOP_METRICS.items():
        add(metric, "unbudgeted", None, field, methods, metric)
    for budget in BUDGETS:
        for policy in POLICIES:
            rows = {name: next(row for row in method["context_budget_results"]
                               if (row["budget"], row["policy"]) == (budget, policy))
                    for name, method in methods.items()}
            add("evidence_recall_single_chunk", policy, budget, "evidence_recall_single_chunk",
                rows, "evidence_recall_single_chunk")
            add("complete_evidence_coverage", policy, budget, "complete_evidence_coverage",
                rows, "complete_evidence_coverage_rate")
    return comparisons


def compare_previous(view, report, prior, bootstrap):
    now, before = ({r["method"]: r for r in run["results"]} for run in (report, prior))
    for name in METHODS_BASELINE:
        require(now[name]["chunks"] == before[name]["chunks"], f"Baseline chunk drift: {view}/{name}")
    core, old_core = (core_ends(methods[PROPOSED]) for methods in (now, before))
    texts, old_texts = (texts_by_document(methods[PROPOSED]) for methods in (now, before))
    current_hits, earlier_hits = (bootstrap.array(methods[PROPOSED]["details"], "hit_at_5")
                                 for methods in (now, before))
    difference = bootstrap.compare(current_hits, earlier_hits)
    return {
        "view": view, "documents": len(core),
        "documents_with_changed_proposed_core_ends": sum(core[doc] != old_core[doc] for doc in core),
        "documents_with_changed_proposed_chunk_texts": sum(texts[doc] != old_texts[doc] for doc in core),
        "recall_at_5_gamma_0_6": before[PROPOSED]["recall_at_5"],
        "recall_at_5_gamma_0": now[PROPOSED]["recall_at_5"],
        "recall_at_5_delta_gamma_0_minus_0_6": difference["delta"],
        "recall_at_5_ci95_low": difference["ci95_low"],
        "recall_at_5_ci95_high": difference["ci95_high"],
    }


def check_illustration(run_dir, tokenizer):
    path = run_dir / "illustration/chunks.json"
    example = read_json(path)
    source = BENCHMARK / "natural_relations/documents.json"
    document = example["document"]
    require(example["source_sha256"] == sha256(source) and document in read_json(source),
            "Illustration source differs from the frozen corpus")
    require(example["config_sha256"] == sha256(FINAL_CONFIG) and example["risk_weight"] == 0
            and not example["encoder"]["runtime_statistics"]["actual_truncation_count"],
            "Illustration configuration or truncation check failed")
    special_tokens = tokenizer.count("")
    by_method = defaultdict(list)
    for chunk in example["chunks"]:
        text = document["text"]
        start, end = chunk["source_start"], chunk["source_end"]
        left, right = chunk["core_start"], chunk["core_end"]
        require(0 <= start <= left < right == end <= len(text), "Illustration spans are invalid")
        require("".join(text[start:end].split()) == "".join(chunk["text"].split()),
                "Illustration chunk does not match its source span")
        require(tokenizer.count(chunk["text"]) - special_tokens == chunk["complete_tokens"]
                and tokenizer.count(text[left:right].strip()) - special_tokens == chunk["core_tokens"],
                "Illustration token count differs")
        if chunk["branch"] == "weighted_argmax":
            require(isclose(0.5 * chunk["semantic_score"] + 0.3 * chunk["size_score"],
                            chunk["weighted_score"]), "Illustration score differs")
        by_method[chunk["method"]].append(right)
    require(len(by_method) == 5 and by_method[PROPOSED] == by_method["Proposed with Fixed Overlap 1"],
            "Illustration does not contain the five methods with the expected core cuts")
    return {"document": document["id"], "methods": len(by_method), "chunks": len(example["chunks"]),
            "json_sha256": sha256(path)}


def summarize(run_dir, mlqa_path):
    methods_csv, budgets_csv, intervals, ablation, gamma = [], [], [], [], []
    verification = {"historical_artifact_checksums": historic_checksums(), "views": {}}
    mlqa_titles = mlqa_groups(mlqa_path)
    protocol = read_json(run_dir / "main/protocol.json")
    tokenizer = ContextBudgetTokenizer.from_pretrained(
        protocol["budget_tokenizer"], protocol["budget_tokenizer_revision"]
    )
    verification["illustration"] = check_illustration(run_dir, tokenizer)
    for view, current, previous in (
        ("article", "main", "main_checked"), ("paragraph", "main", "main_checked"),
        ("mlqa", "main", "main_checked"), ("mlqa_heldout", "heldout", "heldout_matched"),
    ):
        partition = "mlqa" if view == "mlqa_heldout" else view
        current_dir, previous_dir = run_dir / current, PREVIOUS / previous
        current_path = current_dir / partition / "rag_comparison.json.gz"
        previous_path = previous_dir / partition / "rag_comparison.json.gz"
        current_protocol = read_json(current_dir / "protocol.json")
        check_protocol(current_protocol, read_json(previous_dir / "protocol.json"))
        report, prior = read_report(current_path), read_report(previous_path)
        report_config = report["configuration"]
        require(report_config["chunking"] == current_protocol["chunking"]
                and report_config["matched_target_size"] == current_protocol["matched_length_calibration"]["target"],
                f"Saved report config mismatches its protocol: {view}")
        require(report["dataset"] == prior["dataset"] and report["question_evidence"] == prior["question_evidence"],
                f"The prepared dataset differs from the previous run: {view}")
        if partition == "mlqa":
            size, skip = (300, 1300) if view == "mlqa_heldout" else (1000, 300)
            documents, questions, _ = from_mlqa(mlqa_path, size, skip)
            sources = mlqa_titles
        else:
            documents, questions, _ = from_xquad(view)
            sources = {q["id"]: q["article_id"] for q in questions}
        require(_input_digest(documents) == report["dataset"]["prepared_documents_sha256"]
                and _input_digest(questions) == report["dataset"]["prepared_questions_sha256"],
                f"The prepared corpus is not reproducible from source: {view}")
        docs = {doc["id"]: doc["text"] for doc in documents}
        labels = {q["id"]: q for q in report["question_evidence"]}
        bootstrap = SourceBootstrap(labels, sources, repetitions=5000, seed=2026)
        methods = {r["method"]: r for r in report["results"]}
        require(set(methods) == {PROPOSED, *METHODS_BASELINE, *ABLATIONS}, f"Wrong methods: {view}")
        require(report_config["encoder"]["runtime_statistics"]["actual_truncation_count"] == 0,
                f"An encoder input was truncated: {view}")
        for method in methods.values():
            require(method["encoder_overflow_statistics"]["actual_truncation_count"] == 0,
                    f"Truncation occurred in {view}/{method['method']}")
            by_id, combined_labels = recount_index_and_rankings(method, labels)
            recount_coverage(method, by_id, combined_labels, docs)
        methods_csv.extend(method_rows(view, methods, len(labels), len(bootstrap.groups), report["query_embedding_time"]))
        budgets_csv.extend({"view": view} | {key: val for key, val in row.items() if key != "details"}
                           for row in report["context_budget_results"])
        intervals.extend(paired_intervals(view, methods, bootstrap))
        ablation.extend(diagnostics(view, methods, tokenizer))
        gamma.append(compare_previous(view, report, prior, bootstrap))
        verification["views"][view] = {
            "documents": len(documents), "questions": len(labels), "source_articles": len(bootstrap.groups),
            "report_sha256": sha256(current_path), "previous_report_sha256": sha256(previous_path),
            "reference_count_questions": report_config.get("budget_reference_question_ids", []),
        }
        print(f"{view}: {len(methods)} methods independently checked", flush=True)
    verification["bootstrap"] = {
        "repetitions": 5000, "seed": 2026, "level": 0.95, "unit": "paired source articles",
        "resampling": "XQuAD article_id or MLQA original article title, with all questions per cluster",
        "estimator": "question-micro paired difference, percentile intervals without multiplicity adjustment",
    }
    for filename, rows in (
        ("method_metrics.csv", methods_csv), ("budget_metrics.csv", budgets_csv),
        ("paired_source_bootstrap.csv", intervals), ("ablation_cut_overlap.csv", ablation),
        ("gamma_comparison.csv", gamma),
    ):
        write_csv(run_dir / filename, rows)
    _write_json(run_dir / "analysis_verification.json", verification)


def checksums(run_dir, action):
    path = run_dir / "SHA256SUMS.json"
    digests = {file.relative_to(run_dir).as_posix(): sha256(file)
               for file in sorted(run_dir.rglob("*")) if file.is_file() and file != path}
    if action == "write":
        _write_json(path, digests)
    else:
        require(read_json(path) == digests, "Artifact checksums or file list differ")
    print(f"{len(digests)} artifact checksums: {action}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--mlqa-zip", type=Path)
    parser.add_argument("--checksums", choices=("write", "verify"))
    args = parser.parse_args()
    if args.checksums:
        checksums(args.run_dir, args.checksums)
    elif args.mlqa_zip is None:
        parser.error("--mlqa-zip is required to verify and summarize the experiments")
    else:
        summarize(args.run_dir, args.mlqa_zip)


if __name__ == "__main__":
    main()
