"""Trace the production boundary decisions at both frozen risk weights."""

import argparse
from collections import Counter
from dataclasses import replace
from pathlib import Path

from evaluation.review_benchmark import DEFAULT_CONFIG, _write_json
from evaluation.review_datasets import STRESS, from_stress, read_json, sha256

from boundary import create_candidate_boundaries
from boundary_scorer import (
    calculate_boundary_semantic_drop, calculate_size_score, normalize_semantic_drops,
    score_boundaries,
)
from chunk_spans import align_chunk_spans
from chunking_config import ChunkingConfig
from dependency_rules import dependency_risk
from encoder import EncoderConfig, SentenceEncoder
from semantic_chunker import create_first_chunk
from semantic_similarity import configure_encoder
from sentence_splitter import split_sentence_spans


def trace_document(text, config, encoder):
    counts = encoder.content_token_count
    alternatives = [replace(config, risk_weight=gamma) for gamma in (0.0, 0.6)]
    pending = [(text, 0), (text, 0)]
    steps = []
    ends = [[], []]
    while any(rest for rest, _ in pending):
        # Compare both gammas on each reachable state. Follow separate paths if
        # an earlier cut made the remaining texts differ.
        rest, offset = next(state for state in pending if state[0])
        active = [index for index, state in enumerate(pending) if state == (rest, offset)]
        spans = split_sentence_spans(rest, config.sentence_splitter)
        sentences = [span.text for span in spans]
        full_length = counts(" ".join(sentences))
        candidates = create_candidate_boundaries(sentences, counts)
        valid = [config.minimum <= item.token_count <= config.maximum for item in candidates]
        semantic = iter(normalize_semantic_drops([b for b, ok in zip(candidates, valid) if ok]))
        scores = [score_boundaries(candidates, alternative) for alternative in alternatives]
        positions = align_chunk_spans(text[offset:], [b.left_sentence for b in candidates])
        rows = []
        branch = ("below_minimum" if full_length < config.minimum else
                  "semantic_drop_only" if full_length <= config.maximum else "weighted_argmax")
        for index, (candidate, allowed) in enumerate(zip(candidates, valid)):
            _, end = positions[index]
            if end is None:
                raise ValueError("Cannot align boundary to the source")
            semantic_eligible = (branch == "semantic_drop_only"
                                 and candidate.token_count >= config.minimum
                                 and candidate.prev_sentence is not None
                                 and candidate.next_sentence is not None)
            rows.append({
                "after_sentence_1based": index + 1, "source_boundary": offset + end,
                "cumulative_tokens": candidate.token_count, "left_sentence": candidate.left_sentence,
                "right_sentence": candidate.right_sentence, "valid_size_range": allowed,
                "eligible_in_actual_branch": allowed if branch == "weighted_argmax" else semantic_eligible,
                "raw_semantic_drop": calculate_boundary_semantic_drop(candidate),
                "semantic_score": next(semantic) if allowed else None,
                "size_score": calculate_size_score(candidate.token_count, config),
                "R": dependency_risk(candidate.left_sentence, candidate.right_sentence),
                "final_gamma_0": scores[0][index] if allowed else "-inf",
                "final_gamma_0_6": scores[1][index] if allowed else "-inf",
            })
        decisions = []
        for index, alternative in enumerate(alternatives):
            core, remaining = create_first_chunk(rest, alternative, encoder)
            _, end = align_chunk_spans(text[offset:], [core])[0]
            if end is None:
                raise ValueError("Cannot align selected core to the source")
            end += offset
            cut = next((row["after_sentence_1based"] for row in rows
                        if row["source_boundary"] == end), None) if remaining else None
            if remaining and cut is None:
                raise ValueError("Production decision absent from the trace")
            decisions.append({
                "gamma": alternative.risk_weight, "cut_after_sentence_1based": cut,
                "core_end": end, "action": "cut" if remaining else "keep_remainder",
            })
            if index in active:
                pending[index] = (remaining, end)
                ends[index].append(end)
        if decisions[0]["core_end"] != decisions[1]["core_end"]:
            effect = "changed_decision"
        elif not any(row["R"] for row in rows):
            effect = "no_R_signal"
        elif not any(row["R"] and row["valid_size_range"] for row in rows):
            effect = "R_outside_range"
        elif branch != "weighted_argmax":
            effect = "R_ignored_by_branch"
        else:
            effect = "R_active_argmax_unchanged"
        for row in rows:
            row["R_applied"] = bool(row["R"] and row["valid_size_range"] and branch == "weighted_argmax")
            for key, decision in zip(("selected_gamma_0", "selected_gamma_0_6"), decisions):
                row[key] = decision["cut_after_sentence_1based"] == row["after_sentence_1based"]
        steps.append({"source_cursor": offset, "remaining_tokens": full_length, "branch": branch,
                      "effect": effect, "actual_gammas": [alternatives[i].risk_weight for i in active],
                      "decisions": decisions, "candidates": rows})
    return {"core_ends_gamma_0": ends[0], "core_ends_gamma_0_6": ends[1], "steps": steps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(5)
    saved = read_json(DEFAULT_CONFIG)
    model = saved["encoder"]
    config = ChunkingConfig(**saved["chunking"])
    encoder = SentenceEncoder(EncoderConfig(
        model_name=model["model_name"], revision=model["revision"], device="cpu",
        batch_size=16, cache_size=20000, overflow_policy="pool",
    ))
    configure_encoder(encoder)
    documents, questions, _ = from_stress()
    traces = []
    for doc, question in zip(documents, questions):
        traces.append({"document_id": doc["id"], "layout": question["layout"],
                       "family": question["family"], "evidence_spans": question["evidence_spans"],
                       **trace_document(doc["text"], config, encoder)})
    _write_json(args.output, {
        "source_sha256": sha256(STRESS), "config_sha256": sha256(DEFAULT_CONFIG),
        "encoder": encoder.provenance(),
        "score_note": "Size-filtered scorer values are counterfactual when the weighted branch is not used. "
                      "Semantic Score is null and Final Score is -inf outside the size range.",
        "effects": dict(Counter(step["effect"] for doc in traces for step in doc["steps"])),
        "documents": traces,
    })


if __name__ == "__main__":
    main()
