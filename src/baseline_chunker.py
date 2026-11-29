

def fixed_chunk(text, chunk_size = 200, overlap = 30):
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int):
        raise TypeError("chunk_size must be an integer")
    if isinstance(overlap, bool) or not isinstance(overlap, int):
        raise TypeError("overlap must be an integer")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    tokens = text.split()

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + chunk_size

        chunk = tokens[start:end]

        chunks.append(" ".join(chunk))

        if end >=  len(tokens):
            break

        start = end -overlap

    return chunks
import re

from chunking_config import count_length
from sentence_splitter import split_sentence_spans



def fixed_sentence_chunks(
    text: str,
    target_size: int = 180,
    overlap_sentences: int = 1,
    *,
    splitter: str = "regex",
    length_unit: str = "whitespace",
    encoder=None,
) -> list[str]:
    """Greedily pack full sentences and repeat a fixed number at each boundary.

    A sentence larger than the target is retained as a one-sentence chunk. Its
    encoder overflow is then handled by the shared encoder policy, identically
    to every other chunker.
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if isinstance(target_size, bool) or not isinstance(target_size, int) or target_size < 1:
        raise ValueError("target_size must be a positive integer")
    if isinstance(overlap_sentences, bool) or not isinstance(overlap_sentences, int) or overlap_sentences < 0:
        raise ValueError("overlap_sentences must be a nonnegative integer")
    if length_unit not in {"whitespace", "vietnamese_words", "encoder_tokens"}:
        raise ValueError("Unknown fixed chunk length unit")
    spans = split_sentence_spans(text, splitter)
    sentences = [span.text for span in spans]
    if not sentences:
        return []
    if length_unit == "vietnamese_words":
        from underthesea import word_tokenize
        sentence_sizes = [
            sum(any(char.isalnum() for char in word) for word in word_tokenize(sentence))
            for sentence in sentences
        ]
    elif length_unit == "whitespace":
        sentence_sizes = [len(sentence.split()) for sentence in sentences]
    else:
        sentence_sizes = None

    chunks = []
    start = 0
    while start < len(sentences):
        end = start
        size = 0
        while end < len(sentences):
            if sentence_sizes is None:
                candidate = " ".join(sentences[start:end + 1])
                size = count_length(candidate, _count_config(), encoder)
            else:
                size += sentence_sizes[end]
            if end > start and size > target_size:
                break
            end += 1
            if size > target_size:  # a single long sentence is never split
                break
        if end == start:
            end += 1
        chunk = " ".join(sentences[start:end]).strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(sentences):
            break
        next_start = max(start + 1, end - overlap_sentences)
        if next_start <= start:
            raise RuntimeError("Fixed sentence chunker made no progress")
        start = next_start
    return chunks


def _count_config():
    from chunking_config import ChunkingConfig
    return ChunkingConfig(length_unit="encoder_tokens")


def fixed_size_180_overlap(text: str, splitter: str = "regex") -> list[str]:
    unit = "vietnamese_words" if splitter == "underthesea" else "whitespace"
    return fixed_sentence_chunks(text, 180, 1, splitter=splitter, length_unit=unit)


def fixed_size_matched_length(
    text: str, target_size: int, overlap_sentences: int = 1,
    *, splitter: str = "regex", length_unit: str = "encoder_tokens", encoder=None,
) -> list[str]:
    return fixed_sentence_chunks(
        text, target_size, overlap_sentences, splitter=splitter,
        length_unit=length_unit, encoder=encoder,
    )


def paragraph_chunks(text: str) -> list[str]:
    """Use source blank-line boundaries; no QA or evidence information is read."""
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if not text.strip():
        return []
    separator = re.compile(r"(?:\r?\n[ \t]*){2,}")
    chunks = []
    cursor = 0
    for match in separator.finditer(text):
        paragraph = text[cursor:match.start()].strip()
        if paragraph:
            chunks.append(paragraph)
        cursor = match.end()
    paragraph = text[cursor:].strip()
    if paragraph:
        chunks.append(paragraph)
    return chunks
