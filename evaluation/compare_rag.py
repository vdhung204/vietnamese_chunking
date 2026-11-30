"""Corpus-wide RAG comparison with a legacy mode and upgraded chunking options."""

import argparse
import csv
from dataclasses import asdict, replace
from datetime import datetime
import hashlib
import gzip
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
from time import perf_counter
from functools import partial

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from chunking_config import ChunkingConfig
from encoder import (
    BGE_M3_MODEL,
    E5_BASE_MODEL,
    E5_SMALL_MODEL,
    LEGACY_MODEL,
    EncoderConfig,
    SentenceEncoder,
)
from evaluation.evaluate_retrieval import (
    ContextBudgetTokenizer,
    evaluate_context_budgets,
    evaluate_retrieval,
    validate_benchmark,
)
from evaluation.rag_retrieval import build_rag_prompt
from rag.embedder import SharedEmbedder
from rag.rag_pipeline import RAGPipeline


ENCODER_CHOICES = {
    "legacy": LEGACY_MODEL,
    "minilm": LEGACY_MODEL,
    "e5-base": E5_BASE_MODEL,
    "e5-small": E5_SMALL_MODEL,
    "bge-m3": BGE_M3_MODEL,
    LEGACY_MODEL: LEGACY_MODEL,
    E5_BASE_MODEL: E5_BASE_MODEL,
    E5_SMALL_MODEL: E5_SMALL_MODEL,
    BGE_M3_MODEL: BGE_M3_MODEL,
}
FIXED_BUDGET_TOKENIZER = LEGACY_MODEL


def compare_rag(documents, questions, embedder, chunkers, top_k=5, llm=None,
                *, budget_tokenizer=None, budgets=(400, 800),
                budget_policies=("stop_before_overflow",), documents_for_offsets=None,
                compact_evidence=False, budget_reference=None):
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 5:
        raise ValueError("top_k must be at least 5 to compute Recall@5")
    validate_benchmark(documents, questions)
    start = perf_counter()
    query_vectors = embedder.encode_queries([q["question"] for q in questions])
    query_embedding_time = perf_counter() - start
    results = []
    context_results = []
    reference_indexes = sorted({0, len(questions) // 2, len(questions) - 1}) if budget_reference else []
    for name, chunker in chunkers:
        encoder = getattr(embedder, "encoder", None)
        before_stats = dict(encoder.stats) if encoder is not None else {}
        before_lengths = len(encoder.token_lengths) if encoder is not None else 0
        before_truncations = before_stats.get("actual_truncation_count", 0)

        pipeline = RAGPipeline(chunker, embedder, llm).index_documents(documents)
        start = perf_counter()
        # Rank every chunk in the corpus; top-k metrics and budget assembly use
        # the same complete ranking, never a top-5 candidate pool.
        rankings = pipeline.retriever.retrieve_vectors(
            query_vectors, len(pipeline.chunks), decorate_top_k=5
        )
        retrieval_time = perf_counter() - start
        metrics = evaluate_retrieval(questions, rankings, pipeline.chunks, documents)
        method_contexts = []
        context_budget_time = 0.0
        if budget_tokenizer is not None:
            start = perf_counter()
            method_contexts = evaluate_context_budgets(
                questions, rankings, pipeline.chunks, budget_tokenizer,
                budgets=budgets, policies=budget_policies,
                documents=documents_for_offsets or documents,
                retain_context=not compact_evidence,
            )
            context_budget_time = perf_counter() - start
            if reference_indexes:
                reference_rows = evaluate_context_budgets(
                    [questions[i] for i in reference_indexes], [rankings[i] for i in reference_indexes],
                    pipeline.chunks, budget_reference, budgets=budgets, policies=budget_policies,
                    documents=documents_for_offsets or documents, retain_context=not compact_evidence,
                )
                for reference, evaluated in zip(reference_rows, method_contexts, strict=True):
                    if reference["details"] != [evaluated["details"][i] for i in reference_indexes]:
                        raise ValueError(f"Joined context counter differs from reference for {name}")
            for row in method_contexts:
                row["method"] = name
            context_results.extend(method_contexts)
        generation_time = 0.0
        for detail in metrics["details"]:
            if not compact_evidence or llm is not None:
                detail["prompt"] = build_rag_prompt(detail["question"], detail["retrieved"])
            if llm is not None:
                start = perf_counter()
                detail["answer"] = llm.generate(detail["prompt"])
                generation_time += perf_counter() - start
            if compact_evidence:
                detail["retrieved"] = [
                    {key: chunk[key] for key in ("chunk_id", "rank", "score")}
                    for chunk in detail["retrieved"]
                ]

        chunk_lengths = [c.get("encoder_input_tokens") for c in pipeline.chunks
                         if c.get("encoder_input_tokens") is not None]
        core_token_lengths = [c.get("core_content_tokens") for c in pipeline.chunks
                              if c.get("core_content_tokens") is not None]
        complete_content_lengths = [c.get("complete_content_tokens") for c in pipeline.chunks
                                    if c.get("complete_content_tokens") is not None]
        max_length = encoder.max_seq_length if encoder is not None else None
        method_lengths = encoder.token_lengths[before_lengths:] if encoder is not None else []
        overflow_count = sum(length > max_length for length in method_lengths) if max_length else 0
        actual_truncations = (
            encoder.stats.get("actual_truncation_count", 0) - before_truncations
            if encoder is not None else 0
        )
        overflow_stats = _length_statistics(method_lengths, overflow_count, max_length)
        overflow_stats.update(
            chunk_overflow_count=pipeline.original_chunk_overflow_count,
            chunk_count=len(pipeline.chunks),
            chunks_changed_by_overflow=(
                pipeline.overflow_split_chunks
                if encoder is not None and encoder.config.overflow_policy == "split"
                else pipeline.original_chunk_overflow_count
                if encoder is not None and encoder.config.overflow_policy == "truncate"
                else 0
            ),
            overflow_split_segments=pipeline.overflow_split_segments,
            pooled_passage_chunks=(
                pipeline.original_chunk_overflow_count
                if encoder is not None and encoder.config.overflow_policy == "pool" else 0
            ),
            actual_truncation_count=actual_truncations,
            overflow_policy=encoder.config.overflow_policy if encoder is not None else None,
        )
        results.append(dict(
            method=name,
            num_documents=len(documents),
            num_questions=len(questions),
            num_chunks=len(pipeline.chunks),
            avg_chunk_words=sum(len(c["text"].split()) for c in pipeline.chunks) / len(pipeline.chunks),
            avg_chunk_core_tokens=(sum(core_token_lengths) / len(core_token_lengths)
                                   if core_token_lengths else None),
            avg_chunk_complete_tokens=(sum(complete_content_lengths) / len(complete_content_lengths)
                                       if complete_content_lengths else None),
            avg_encoder_input_tokens=(sum(chunk_lengths) / len(chunk_lengths) if chunk_lengths else None),
            chunking_time=pipeline.chunking_time,
            embedding_time=pipeline.embedding_time,
            indexing_time=pipeline.chunking_time + pipeline.embedding_time,
            retrieval_time=retrieval_time,
            context_budget_time=context_budget_time,
            generation_time=generation_time,
            encoder_overflow_statistics=overflow_stats,
            chunks=pipeline.chunks,
            context_budget_results=method_contexts,
            **metrics,
        ))

    encoder = getattr(embedder, "encoder", None)
    configuration = dict(
        embedding_model=encoder.model_name if encoder is not None else getattr(embedder.model, "name_or_path", None),
        encoder=encoder.provenance() if encoder is not None else None,
        top_k=top_k,
        metric="cosine",
        tie_break="stable corpus order",
        ranking_scope="entire corpus; no top-k candidate truncation before context budgeting",
        evidence_match=("All labeled spans in one chunk for explicit multi-span questions; "
                        "otherwise NFC/casefold/whitespace-normalized substring in the labeled document"),
        compact_evidence=compact_evidence,
        chunking_length_unit=None,
        overflow_policy=encoder.config.overflow_policy if encoder is not None else None,
        context_budgets=list(budgets) if budget_tokenizer is not None else [],
        budget_tokenizer=budget_tokenizer.name if budget_tokenizer is not None else None,
        budget_policy=list(budget_policies) if budget_tokenizer is not None else [],
        **({"budget_reference_question_ids": [questions[i]["id"] for i in reference_indexes]}
           if reference_indexes else {}),
        llm=asdict(llm.config) if llm is not None else None,
        prompt_template=build_rag_prompt("{question}", []),
    )
    return dict(
        configuration=configuration,
        query_embedding_time=query_embedding_time,
        results=results,
        context_budget_results=context_results,
    )


def _length_statistics(lengths, overflow_count, max_length):
    if lengths:
        ordered = sorted(lengths)
        p95 = ordered[min(len(ordered) - 1, int(.95 * len(ordered) + .999999) - 1)]
        mean = sum(ordered) / len(ordered)
        median = (ordered[(len(ordered) - 1) // 2] + ordered[len(ordered) // 2]) / 2
        maximum = ordered[-1]
    else:
        mean = median = p95 = maximum = 0
    return dict(
        mean_token_length=mean,
        median_token_length=median,
        p95_token_length=p95,
        maximum_token_length=maximum,
        overflow_count=overflow_count,
        overflow_rate=overflow_count / len(lengths) if lengths else 0.0,
        encoder_max_seq_length=max_length,
    )


def write_results(report, output_dir: Path, *, compress_details=False):
    output_dir.mkdir(parents=True, exist_ok=True)
    details_path = output_dir / ("rag_comparison.json.gz" if compress_details else "rag_comparison.json")
    targets = [details_path, output_dir / "rag_comparison.csv",
               output_dir / "context_budget_results.csv", output_dir / "encoder_overflow_statistics.csv"]
    existing = [path.name for path in targets if path.exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing experiment output: {', '.join(existing)}")
    opener = gzip.open if compress_details else open
    with opener(details_path, "xt", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=None if compress_details else 2)
    rows = [{key: value for key, value in result.items()
             if key not in {"chunks", "details", "context_budget_results", "encoder_overflow_statistics"}}
            | {f"overflow_{key}": value for key, value in result["encoder_overflow_statistics"].items()}
            for result in report["results"]]
    with (output_dir / "rag_comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        if rows:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
    contexts = report.get("context_budget_results", [])
    with (output_dir / "context_budget_results.csv").open("w", encoding="utf-8", newline="") as stream:
        if contexts:
            fields = [key for key, value in contexts[0].items() if key != "details"]
            writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(contexts)
    with (output_dir / "encoder_overflow_statistics.csv").open("w", encoding="utf-8", newline="") as stream:
        if rows:
            fields = [key for key in rows[0] if key.startswith("overflow_")]
            writer = csv.DictWriter(stream, fieldnames=["method", *fields], extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow(row)


def _load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _chunker_list(method_names, config, encoder, matched_target_size):
    from baseline_chunker import (
        fixed_sentence_chunks,
        fixed_size_180_overlap,
        fixed_size_matched_length,
        paragraph_chunks,
    )
    from baselines.maxmin_semantic_chunker import maxmin_semantic_chunk
    from semantic_chunker import semantic_chunk

    def capped_maxmin(text):
        return [
            piece
            for cluster in maxmin_semantic_chunk(text, config=config, encoder=encoder)
            for piece in fixed_sentence_chunks(
                cluster, config.maximum, 0, splitter=config.sentence_splitter,
                length_unit=config.length_unit, encoder=encoder,
            )
        ]

    registry = {
        "fixed180": ("Fixed-size 180 + sentence overlap", partial(
            fixed_size_180_overlap, splitter=config.sentence_splitter)),
        "matched": ("Fixed-size matched length", partial(
            fixed_size_matched_length,
            target_size=matched_target_size,
            overlap_sentences=1,
            splitter=config.sentence_splitter,
            length_unit=config.length_unit,
            encoder=encoder,
        )),
        "paragraph": ("Paragraph Chunking", paragraph_chunks),
        "maxmin": ("Max-Min", partial(maxmin_semantic_chunk, config=config, encoder=encoder)),
        "maxmin-capped": ("Max-Min capped", capped_maxmin),
        "proposed": ("Proposed", partial(semantic_chunk, config=config, encoder=encoder)),
        "proposed-no-r": ("Proposed without R", partial(
            semantic_chunk, config=replace(config, risk_weight=0.0), encoder=encoder)),
    }
    if "matched" in method_names and matched_target_size is None:
        raise ValueError("--matched-target-size is required for the matched baseline; derive it on dev first")
    return [registry[name] for name in method_names]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--documents", type=Path, default=ROOT / "data/test_case.json")
    parser.add_argument("--questions", type=Path, default=ROOT / "data/benchmark/questions.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--ollama", action="store_true", help="Generate answers with local Ollama")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--encoder", choices=sorted(ENCODER_CHOICES))
    parser.add_argument("--revision")
    parser.add_argument("--device", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--max-seq-length", type=int)
    parser.add_argument("--overflow-policy", choices=("error", "truncate", "split", "pool"))
    parser.add_argument("--chunking-config", type=Path,
                        help="JSON with a dev-calibrated chunking block and optional matched_target_size")
    parser.add_argument("--length-unit", choices=("whitespace", "encoder_tokens"))
    parser.add_argument("--min-size", type=int)
    parser.add_argument("--target-size", type=int)
    parser.add_argument("--max-size", type=int)
    parser.add_argument("--sentence-splitter", choices=("regex", "underthesea"))
    parser.add_argument("--methods", nargs="+",
                        choices=("fixed180", "matched", "paragraph", "maxmin", "maxmin-capped",
                                 "proposed", "proposed-no-r"),
                        default=("maxmin", "proposed"))
    parser.add_argument("--compact-evidence", action="store_true")
    parser.add_argument("--matched-target-size", type=int)
    parser.add_argument("--context-budgets", nargs="+", type=int, default=(400, 800))
    parser.add_argument("--budget-tokenizer", default=FIXED_BUDGET_TOKENIZER)
    parser.add_argument("--budget-policies", nargs="+",
                        choices=("stop_before_overflow", "skip_overflow", "truncate_last_chunk"),
                        default=("stop_before_overflow",))
    parser.add_argument("--smoke-dev", action="store_true",
                        help="Use a small, source-title-disjoint subset of the dev split")
    parser.add_argument("--smoke-documents", type=int, default=5)
    args = parser.parse_args()
    if args.top_k < 5:
        parser.error("--top-k must be >= 5 for Recall@5")
    if args.smoke_documents < 1:
        parser.error("--smoke-documents must be positive")

    if args.smoke_dev:
        args.documents = ROOT / "data/benchmark/xquad_vi/paragraph/dev/documents.json"
        args.questions = ROOT / "data/benchmark/xquad_vi/paragraph/dev/questions.json"
    documents, questions = _load_json(args.documents), _load_json(args.questions)
    if args.smoke_dev:
        documents = documents[:args.smoke_documents]
        doc_ids = {doc["id"] for doc in documents}
        questions = [q for q in questions if q["document_id"] in doc_ids]
    validate_benchmark(documents, questions)

    saved_config = _load_json(args.chunking_config) if args.chunking_config else {}
    saved_encoder = saved_config.get("encoder", {})
    if args.encoder and saved_encoder.get("model_name") \
            and ENCODER_CHOICES[args.encoder] != saved_encoder["model_name"]:
        parser.error("The chunking config was calibrated for a different encoder; recalibrate on dev first")
    if args.revision and saved_encoder.get("revision") and args.revision != saved_encoder["revision"]:
        parser.error("The chunking config was calibrated for a different model revision; recalibrate on dev first")
    model_name = (ENCODER_CHOICES[args.encoder] if args.encoder else
                  saved_encoder.get("model_name", LEGACY_MODEL))
    revision = args.revision or saved_encoder.get("revision")
    device = args.device or saved_encoder.get("device", "auto")
    batch_size = args.batch_size or saved_encoder.get("batch_size", 16)
    overflow_policy = args.overflow_policy or saved_encoder.get("overflow_policy") \
        or ("truncate" if model_name == LEGACY_MODEL else "split")
    encoder_config = EncoderConfig(
        model_name=model_name,
        revision=revision,
        device=device,
        batch_size=batch_size,
        max_seq_length=args.max_seq_length or saved_encoder.get("max_seq_length"),
        overflow_policy=overflow_policy,
        cache_size=saved_encoder.get("cache_size", 8192),
        query_prefix=saved_encoder.get("query_prefix"),
        passage_prefix=saved_encoder.get("passage_prefix"),
        similarity_prefix=saved_encoder.get("similarity_prefix"),
    )
    encoder = SentenceEncoder(encoder_config)
    from semantic_similarity import configure_encoder
    configure_encoder(encoder)
    saved_chunking = saved_config.get("chunking", {})
    selected_length_unit = args.length_unit or saved_chunking.get("length_unit", "whitespace")
    selected_splitter = args.sentence_splitter or saved_chunking.get("sentence_splitter", "regex")
    if saved_chunking and args.length_unit and args.length_unit != saved_chunking.get("length_unit") \
            and any(value is None for value in (args.min_size, args.target_size, args.max_size)):
        parser.error("Changing length_unit requires a new explicit MIN/TARGET/MAX triple; "
                     "values are never carried across units")
    if selected_length_unit == "encoder_tokens" and not saved_chunking and any(
        value is None for value in (args.min_size, args.target_size, args.max_size)
    ):
        parser.error("encoder_tokens requires explicit --min-size/--target-size/--max-size "
                     "or a dev-calibrated --chunking-config")
    chunking_config = ChunkingConfig(
        args.min_size if args.min_size is not None else saved_chunking.get("minimum", 120),
        args.target_size if args.target_size is not None else saved_chunking.get("target", 180),
        args.max_size if args.max_size is not None else saved_chunking.get("maximum", 240),
        selected_length_unit,
        selected_splitter,
    )
    if selected_length_unit == "encoder_tokens" and saved_chunking:
        print("Using dev-calibrated token thresholds from the supplied config.")
    if args.overflow_policy is None and overflow_policy == "truncate":
        print("Legacy profile explicitly enables truncation and records each overflow in the report.")
    if overflow_policy == "split":
        print("Overlong inputs are split at tokenizer offsets; the report marks changed chunks as a length-limited variant.")

    matched_target_size = args.matched_target_size or saved_config.get("matched_target_size")
    chunkers = _chunker_list(args.methods, chunking_config, encoder, matched_target_size)
    embedder = SharedEmbedder(encoder=encoder)
    budget_tokenizer = ContextBudgetTokenizer.from_pretrained(args.budget_tokenizer)
    llm = None
    if args.ollama:
        from rag.llm_client import OllamaClient
        llm = OllamaClient(base_url=args.ollama_url)
    report = compare_rag(
        documents, questions, embedder, chunkers, args.top_k, llm,
        budget_tokenizer=budget_tokenizer,
        budgets=tuple(args.context_budgets),
        budget_policies=tuple(args.budget_policies),
        documents_for_offsets=documents,
        compact_evidence=args.compact_evidence,
    )
    report["configuration"].update(
        chunking=asdict(chunking_config),
        matched_target_size=matched_target_size,
        methods=[name for name, _ in chunkers],
        budget_tokenizer_policy="fixed across methods and encoder runs",
        baseline_policies={
            "Fixed-size 180 + sentence overlap": (
                f"180 {'Vietnamese words' if selected_splitter == 'underthesea' else 'whitespace units'}; "
                "greedily pack complete sentences; repeat one sentence when the window permits; "
                "keep a single over-target sentence intact before shared overflow handling."
            ),
            "Fixed-size matched length": (
                "Target derived from mean complete Proposed chunk length on dev; one-sentence fixed overlap; "
                "target and achieved core/complete lengths are recorded separately."
            ),
            "Paragraph Chunking": (
                "One chunk per source blank-line-delimited paragraph; no QA/evidence boundary input; "
                "overlong paragraphs use the shared overflow policy."
            ),
            "Max-Min": "Sentence-cluster baseline with the shared encoder, splitter, retrieval, and overflow policy.",
            "Proposed": "Existing semantic score, Risk Penalty, and Dynamic Overlap with explicit length units.",
        },
        context_budget_selection=(
            "Full-corpus cosine ranking; concatenate whole ranked chunks, count overlap repetitions and "
            "separators with the fixed budget tokenizer under the policies listed in budget_policy."
        ),
        chunking_config_path=str(args.chunking_config) if args.chunking_config else None,
    )
    report["provenance"] = dict(
        created_at=datetime.now().astimezone().isoformat(),
        python=platform.python_version(),
        packages={name: importlib.metadata.version(name)
                  for name in ("numpy", "sentence-transformers", "transformers", "torch")},
        input_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in (args.documents, args.questions, args.chunking_config) if path is not None},
        git_commit=_git_commit(),
        smoke_dev=args.smoke_dev,
        documents=len(documents),
        questions=len(questions),
        timing="One run per method; shared query vectors; full-corpus ranking; initialization excluded.",
    )
    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output_dir = ROOT / "evaluation/results" / f"run_{stamp}"
    write_results(report, args.output_dir)
    for result in report["results"]:
        print(f"{result['method']}: chunks={result['num_chunks']} "
              f"Recall@5={result['recall_at_5']:.4f} "
              f"overflow={result['encoder_overflow_statistics']['overflow_count']} "
              f"time={result['indexing_time'] + result['retrieval_time']:.2f}s")
    print(f"Results: {args.output_dir}")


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
