"""Vietnamese semantic chunker with explicit length-unit configuration."""

from boundary import CandidateBoundary, create_candidate_boundaries
from chunking_config import ChunkingConfig, count_length
from dynamic_overlap import get_overlap_sentences
from sentence_splitter import split_sentences
from boundary_scorer import (
    MAX_TOKENS,
    MIN_TOKENS,
    TARGET_TOKENS,
    score_boundaries,
    calculate_boundary_semantic_drop,
)


SEMANTIC_DROP_THRESHOLD = 0.30


def _settings(config: ChunkingConfig | None) -> ChunkingConfig:
    if config is not None:
        return config
    # Preserve historical constants, including parameter-study adapters that patch them.
    return ChunkingConfig(MIN_TOKENS, TARGET_TOKENS, MAX_TOKENS, "whitespace", "regex")


def _length_counter(settings: ChunkingConfig, encoder=None):
    return lambda text: count_length(text, settings, encoder)


def select_best_boundary(
    candidates: list[CandidateBoundary], config: ChunkingConfig | None = None,
    *, scoring_weights: tuple[float, float] | None = None,
) -> CandidateBoundary | None:
    if not candidates:
        return None
    if scoring_weights is not None:
        scores = score_boundaries(candidates, config, scoring_weights=scoring_weights)
    else:
        scores = score_boundaries(candidates) if config is None else score_boundaries(candidates, config)
    best_score = max(scores)
    if best_score == float("-inf"):
        return None
    return candidates[scores.index(best_score)]


def split_at_boundary(
    sentences: list[str], boundary: CandidateBoundary
) -> tuple[list[str], list[str]]:
    if not sentences or boundary is None:
        return [], []
    return sentences[:boundary.position + 1], sentences[boundary.position + 1:]


def select_strong_semantic_boundary(
    boundaries: list[CandidateBoundary], config: ChunkingConfig | None = None
) -> CandidateBoundary | None:
    settings = _settings(config)
    best_boundary = None
    best_drop = float("-inf")
    for boundary in boundaries:
        if boundary.token_count < settings.minimum:
            continue
        semantic_drop = calculate_boundary_semantic_drop(boundary)
        if semantic_drop is not None and semantic_drop > best_drop:
            best_drop = semantic_drop
            best_boundary = boundary
    return best_boundary


def create_first_chunk(
    text: str,
    config: ChunkingConfig | None = None,
    encoder=None,
    *,
    scoring_weights: tuple[float, float] | None = None,
) -> tuple[str, str]:
    explicit_config = config
    settings = _settings(config)
    sentences = split_sentences(text, settings.sentence_splitter)
    if not sentences:
        return "", ""

    joined = " ".join(sentences)
    length = count_length(joined, settings, encoder)
    if length < settings.minimum:
        return joined, ""

    length_counter = _length_counter(settings, encoder)
    boundaries = create_candidate_boundaries(
        sentences,
        length_counter if settings.length_unit == "encoder_tokens" else None,
    )
    if length <= settings.maximum:
        best_semantic_boundary = select_strong_semantic_boundary(boundaries, explicit_config)
        if best_semantic_boundary is None:
            return joined, ""
        semantic_drop = calculate_boundary_semantic_drop(best_semantic_boundary)
        if semantic_drop >= SEMANTIC_DROP_THRESHOLD:
            left, right = split_at_boundary(sentences, best_semantic_boundary)
            return " ".join(left), " ".join(right)
        return joined, ""

    best_boundary = select_best_boundary(boundaries, explicit_config, scoring_weights=scoring_weights)
    if best_boundary is None:
        # Explicit legacy fallback: keep remaining source together. The shared
        # encoder's overflow policy checks this before any embedding call.
        return joined, ""
    left, right = split_at_boundary(sentences, best_boundary)
    return " ".join(left), " ".join(right)


def semantic_chunk(
    text: str, config: ChunkingConfig | None = None, encoder=None, *,
    scoring_weights: tuple[float, float] | None = None, fixed_overlap: int | None = None,
) -> list[str]:
    """Chunk using the normal policy or explicit single-component ablation settings.

    Scoring weights, in semantic/size order, affect only the weighted branch.
    An explicit fixed overlap replaces the dynamic rule, with zero disabling it.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    settings = _settings(config)
    chunks = []
    remaining_text = text
    pending_overlap = []

    while remaining_text:
        chunk, new_remaining_text = create_first_chunk(
            remaining_text, config, encoder, scoring_weights=scoring_weights
        )
        if not chunk:
            break
        chunk_sentences = split_sentences(chunk, settings.sentence_splitter)
        remaining_sentences = split_sentences(new_remaining_text, settings.sentence_splitter)
        output_chunk = " ".join(pending_overlap + chunk_sentences)
        if output_chunk.strip():
            chunks.append(output_chunk)
        if fixed_overlap is None:
            pending_overlap = get_overlap_sentences(chunk_sentences, remaining_sentences)
        else:
            pending_overlap = chunk_sentences[-fixed_overlap:] if fixed_overlap and remaining_sentences else []
        if new_remaining_text == remaining_text:
            raise RuntimeError("Chunker made no progress; refusing an infinite loop")
        remaining_text = new_remaining_text
    return chunks
