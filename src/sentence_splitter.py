"""Vietnamese sentence splitting with a legacy mode and source offsets."""

from dataclasses import dataclass
from functools import lru_cache
import re


@dataclass(frozen=True)
class SentenceSpan:
    text: str
    start: int
    end: int


_LEGACY_BOUNDARY = re.compile(r"(?<=[.?!])\s+")


def _trimmed_span(text: str, start: int, end: int) -> SentenceSpan | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start == end:
        return None
    return SentenceSpan(text[start:end], start, end)


def _legacy_spans(text: str) -> list[SentenceSpan]:
    spans = []
    cursor = 0
    for boundary in _LEGACY_BOUNDARY.finditer(text):
        item = _trimmed_span(text, cursor, boundary.start())
        if item is not None:
            spans.append(item)
        cursor = boundary.end()
    item = _trimmed_span(text, cursor, len(text))
    if item is not None:
        spans.append(item)
    return spans


def _normalized_with_offsets(text: str) -> tuple[str, list[int], list[int]]:
    """Collapse whitespace and retain a map back to source character spans."""
    chars, starts, ends = [], [], []
    index = 0
    while index < len(text):
        if text[index].isspace():
            end = index + 1
            while end < len(text) and text[end].isspace():
                end += 1
            if chars and end < len(text):
                chars.append(" ")
                starts.append(index)
                ends.append(end)
            index = end
        else:
            chars.append(text[index])
            starts.append(index)
            ends.append(index + 1)
            index += 1
    return "".join(chars), starts, ends


def _align_underthesea_output(text: str, sentences: list[str]) -> list[SentenceSpan]:
    normalized_source, starts, ends = _normalized_with_offsets(text)
    spans = []
    cursor = 0
    closers = set('"\'”’»)]}')
    for sentence in sentences:
        candidate = " ".join(sentence.split())
        if not candidate:
            continue
        found = normalized_source.find(candidate, cursor)
        if found < 0 or normalized_source[cursor:found].strip():
            raise ValueError(
                "underthesea sentence output could not be aligned to the original text; "
                "refusing to lose or rewrite source characters"
            )
        end = found + len(candidate)
        source_start = starts[found]
        source_end = ends[end - 1]
        cursor = end
        if spans and source_start == spans[-1].end:
            # Keep closing quotes and contiguous punctuation with the sentence
            # they close, even when underthesea returns them as a new sentence.
            previous = spans[-1]
            while source_start < source_end and text[source_start] in closers | {'.', '!', '?'}:
                source_start += 1
            if source_start > previous.end:
                spans[-1] = SentenceSpan(text[previous.start:source_start], previous.start, source_start)
        item = _trimmed_span(text, source_start, source_end)
        if item is not None:
            spans.append(item)
    if normalized_source[cursor:].strip():
        raise ValueError("underthesea sentence output omitted trailing source text")
    return spans


@lru_cache(maxsize=4096)
def _underthesea_spans(text: str) -> tuple[SentenceSpan, ...]:
    from underthesea import sent_tokenize
    return tuple(_align_underthesea_output(text, sent_tokenize(text)))


def split_sentence_spans(text: str, splitter: str = "regex") -> list[SentenceSpan]:
    """Return ordered sentence spans whose text is an exact source substring."""
    if text is None or not isinstance(text, str) or not text.strip():
        return []
    if splitter in {"regex", "legacy", "legacy_regex"}:
        return _legacy_spans(text)
    if splitter != "underthesea":
        raise ValueError("splitter must be 'regex' or 'underthesea'")
    return list(_underthesea_spans(text))


def split_sentences(text: str, splitter: str = "regex") -> list[str]:
    """Split text without changing sentence order, punctuation, or source wording."""
    return [span.text for span in split_sentence_spans(text, splitter)]
