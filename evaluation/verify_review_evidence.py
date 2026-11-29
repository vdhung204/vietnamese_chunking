"""Recount saved contexts and verify review aggregate tables without model inference."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

from evaluation.evaluate_retrieval import ContextBudgetTokenizer, contains_evidence


ROOT = Path(__file__).resolve().parents[1]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_matches(path, digest):
    if not path.is_file():
        return False
    raw = path.read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    # Git can check the same source out with LF or CRLF. Evidence artifact
    # checksums, in contrast, always apply to the exact stored bytes.
    return any(hashlib.sha256(content).hexdigest() == digest
               for content in (raw, lf, lf.replace(b"\n", b"\r\n")))


def verify_view(directory, protocol, tokenizer):
    with gzip.open(directory / "rag_comparison.json.gz", "rt", encoding="utf-8") as stream:
        report = json.load(stream)
    with (directory / "context_budget_results.csv").open(encoding="utf-8", newline="") as stream:
        table = {(row["method"], int(row["budget"]), row["policy"]): row
                 for row in csv.DictReader(stream)}
    labels = {q.pop("id"): q for q in report["question_evidence"]}
    require(len(labels) == report["dataset"]["questions"], f"{directory.name}: missing labels")
    require(report["configuration"]["encoder"]["runtime_statistics"]["actual_truncation_count"] == 0,
            f"{directory.name}: an encoder input was truncated")
    coverage = []
    for method in report["results"]:
        name = method["method"]
        chunks = {c["chunk_id"]: c for c in method["chunks"]}
        stats = method["encoder_overflow_statistics"]
        require(len(chunks) == method["num_chunks"] and not stats["actual_truncation_count"],
                f"{directory.name}/{name}: chunk count or truncation does not agree")
        require(all(c["source_start"] is not None for c in chunks.values()),
                f"{directory.name}/{name}: a chunk lacks source offsets")
        q_by_id = {q["question_id"]: q | labels[q["question_id"]] for q in method["details"]}
        require(q_by_id.keys() == labels.keys(), f"{directory.name}/{name}: incomplete question coverage")
        for row in method["context_budget_results"]:
            budget = row["budget"]
            key = (name, budget, row["policy"])
            summary = table.pop(key)
            lengths, hits, past_five, selected_count, contexts_over_five = [], 0, 0, 0, 0
            observed = set()
            for detail in row["details"]:
                qid = detail["question_id"]
                selected = [chunks[cid] for cid in detail["selected_chunk_ids"]]
                used = tokenizer.count("\n\n".join(c["text"] for c in selected)) if selected else 0
                require(0 <= used <= budget and used == detail["actual_context_tokens"],
                        f"{directory.name}/{key}/{qid}: context token count does not agree")
                matches = [i for i, chunk in enumerate(selected, 1)
                           if contains_evidence(chunk, q_by_id[qid])]
                original_rank = detail["first_evidence_rank"]
                require(bool(matches) == detail["evidence_recall_single_chunk"] == bool(original_rank),
                        f"{directory.name}/{key}/{qid}: hit or first rank does not agree")
                if matches and row["policy"] == "stop_before_overflow":
                    require(original_rank == matches[0], f"{directory.name}/{key}/{qid}: rank is not a prefix")
                require(len(selected) == detail["selected_chunk_count"] and qid not in observed,
                        f"{directory.name}/{key}/{qid}: duplicated question or incorrect chunk count")
                observed.add(qid)
                hits += bool(matches)
                past_five += bool(original_rank and original_rank > 5)
                selected_count += len(selected)
                contexts_over_five += len(selected) > 5
                lengths.append(used)
            count = len(labels)
            require(observed == labels.keys(), f"{directory.name}/{key}: incomplete budget question coverage")
            for field, actual in {
                "evidence_recall_single_chunk": hits / count,
                "mean_actual_context_tokens": sum(lengths) / count,
                "hits_past_five": past_five,
                "average_retrieved_chunks": selected_count / count,
            }.items():
                require(math.isclose(actual, row[field]) and math.isclose(actual, float(summary[field])),
                        f"{directory.name}/{key}: incorrect aggregate {field}")
            coverage.append({"method": name, "budget": budget, "questions": count,
                             "hits": hits, "hits_past_five": past_five,
                             "contexts_with_more_than_five_chunks": contexts_over_five,
                             "max_context_tokens": max(lengths)})
    require(not table and {row["budget"] for row in coverage} == set(protocol["budgets"]),
            f"{directory.name}: unexpected results or missing budget")
    return coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    protocol = json.loads((args.run / "protocol.json").read_text(encoding="utf-8"))
    tokenizer = ContextBudgetTokenizer.from_pretrained(
        protocol["budget_tokenizer"], protocol["budget_tokenizer_revision"]
    )
    views = {view: verify_view(args.run / view, protocol, tokenizer) for view in protocol["views"]}
    files = sorted(path for path in args.run.rglob("*") if path.is_file() and path != args.output)
    evidence = {
        "checks": ["every saved context recounted without tokenizer truncation",
                   "context never exceeds its budget", "single-chunk hits and aggregates recomputed",
                   "full-ranking evidence rank checked for prefix selection", "no truncation during encoding"],
        "views": views,
        "artifact_sha256": {path.relative_to(args.run).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                            for path in files},
        "source_differs_from_run": [
            name for name, digest in protocol["code_sha256"].items()
            if not source_matches(ROOT / name, digest)
        ],
    }
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(evidence, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    for view, rows in views.items():
        print(f"{view}: {sum(row['questions'] for row in rows)} question/method/budget records verified")


if __name__ == "__main__":
    main()
