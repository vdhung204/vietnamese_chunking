"""Calibrate token-size settings from the title-disjoint dev split only."""

import argparse
from datetime import datetime
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from chunking_config import ChunkingConfig
from encoder import E5_BASE_MODEL, EncoderConfig, SentenceEncoder
from semantic_chunker import semantic_chunk
from semantic_similarity import configure_encoder


def summarize(values):
    values = np.asarray(values, dtype=np.int64)
    if not len(values):
        return dict(count=0, mean=0, median=0, p95=0, maximum=0)
    return dict(
        count=int(len(values)),
        mean=float(values.mean()),
        median=float(np.median(values)),
        p95=int(np.percentile(values, 95, method="higher")),
        maximum=int(values.max()),
    )


def calibrate(documents, encoder):
    """Use observed dev chunk lengths, never map old whitespace values to tokens."""
    legacy_settings = ChunkingConfig(120, 180, 240, "whitespace", "underthesea")
    observed_legacy = []
    for document in documents:
        chunks = semantic_chunk(document["text"], legacy_settings, encoder)
        observed_legacy.extend(encoder.content_token_count(chunk) for chunk in chunks)
    if not observed_legacy:
        raise ValueError("Dev split produced no Proposed chunks")

    initial_target = max(24, round(float(np.mean(observed_legacy))))
    empty_overhead = encoder.input_token_count("", "passage")
    safe_content_limit = max(24, encoder.max_seq_length - empty_overhead - 48)
    target = min(initial_target, safe_content_limit - 2)
    minimum = max(16, round(target * 2 / 3))
    maximum = min(round(target * 4 / 3), safe_content_limit)
    if not minimum < target < maximum:
        minimum = max(8, target - max(1, target // 3))
        maximum = min(safe_content_limit, target + max(2, target // 3))
    if not minimum < target < maximum:
        raise ValueError("Dev-derived token sizes cannot fit the model's actual window")

    adjustments = []
    for attempt in range(8):
        settings = ChunkingConfig(minimum, target, maximum, "encoder_tokens", "underthesea")
        complete_lengths = []
        overflows = []
        for document in documents:
            chunks = semantic_chunk(document["text"], settings, encoder)
            for chunk in chunks:
                length = encoder.content_token_count(chunk)
                complete_lengths.append(length)
                if encoder.input_token_count(chunk, "passage") > encoder.max_seq_length:
                    overflows.append(length)
        if not overflows:
            break
        if attempt == 7:
            raise ValueError(
                f"Dev calibration left {len(overflows)} overlong chunk(s); no test set was read"
            )
        old = (minimum, target, maximum)
        # A prespecified 10% downscale of the entire range, applied only on dev.
        target = max(16, round(target * .9))
        minimum = max(8, min(target - 1, round(minimum * .9)))
        maximum = max(target + 1, min(safe_content_limit, round(maximum * .9)))
        adjustments.append(dict(attempt=attempt + 1, from_sizes=old,
                                to_sizes=(minimum, target, maximum),
                                overflowing_dev_chunks=len(overflows)))
    else:
        raise RuntimeError("Unexpected dev calibration loop exit")

    # Matched-length target is the mean of the final Proposed complete chunk
    # lengths on dev, including its carried dynamic overlap.
    matched_mean = float(np.mean(complete_lengths))
    return {
        "chunking": dict(minimum=minimum, target=target, maximum=maximum,
                         length_unit="encoder_tokens", sentence_splitter="underthesea"),
        "matched_target_size": max(1, round(matched_mean)),
        "matched_length_unit": "encoder_tokens",
        "matched_overlap_sentences": 1,
        "calibration_statistics": {
            "legacy_proposed_chunk_content_tokens_on_dev": summarize(observed_legacy),
            "token_proposed_complete_chunk_content_tokens_on_dev": summarize(complete_lengths),
            "encoder_input_window": encoder.max_seq_length,
            "empty_passage_prefix_and_special_tokens": empty_overhead,
            "safe_content_limit_before_overlap": safe_content_limit,
            "dev_overflow_count_after_calibration": 0,
            "adjustments": adjustments,
        },
        "selection_rule": (
            "Initial token target is rounded mean complete Proposed chunk token length on dev "
            "under legacy whitespace segmentation. MIN/MAX retain 2/3 and 4/3 ratios; a 48-token "
            "prefix/special/overlap reserve caps MAX. If upgraded chunks overflow, the full range "
            "is downscaled by a fixed 10% step on dev only. Matched baseline target is rounded "
            "mean complete Proposed token length after this calibration, with one-sentence overlap."
        ),
        "overflow_policy": "split",
        "overflow_policy_description": (
            "Overlong encoder inputs are re-sliced at tokenizer character offsets; each emitted "
            "segment is recorded as a length-limited variant, and actual truncation remains disabled."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path,
                        default=ROOT / "data/benchmark/xquad_vi/paragraph/dev/documents.json")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "evaluation/configs/upgraded_e5_base_underthesea.json")
    parser.add_argument("--encoder", default=E5_BASE_MODEL)
    parser.add_argument("--revision")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing calibration config: {args.output}")
    documents = json.loads(args.documents.read_text(encoding="utf-8"))
    if not documents:
        parser.error("Dev documents file is empty")
    encoder = SentenceEncoder(EncoderConfig(
        model_name=args.encoder,
        revision=args.revision,
        device=args.device,
        batch_size=args.batch_size,
        overflow_policy="split",
    ))
    configure_encoder(encoder)
    result = calibrate(documents, encoder)
    result["encoder"] = encoder.provenance()
    result["provenance"] = dict(
        calibrated_at=datetime.now().astimezone().isoformat(),
        python=platform.python_version(),
        dev_documents=len(documents),
        dev_file=str(args.documents.relative_to(ROOT)) if args.documents.is_relative_to(ROOT) else str(args.documents),
        dev_sha256=hashlib.sha256(args.documents.read_bytes()).hexdigest(),
        git_commit=_git_commit(),
        test_data_read=False,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"chunking": result["chunking"],
                      "matched_target_size": result["matched_target_size"],
                      "statistics": result["calibration_statistics"]}, ensure_ascii=False, indent=2))
    print(f"Calibration config: {args.output}")


def _git_commit():
    import subprocess
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    main()
