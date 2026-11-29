"""Best-effort exact source alignment for text-only chunker interfaces."""


def _normalized_map(text: str, *, compact=False):
    chars, starts, ends = [], [], []
    index = 0
    while index < len(text):
        if text[index].isspace():
            end = index + 1
            while end < len(text) and text[end].isspace():
                end += 1
            if not compact and chars and end < len(text):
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


def align_chunk_spans(source: str, chunk_texts: list[str]) -> list[tuple[int | None, int | None]]:
    """Map normalized chunk text back to original source character intervals.

    Chunkers retain a list[str] public API. Whitespace may be normalized while
    joining sentences, so matching is done on collapsed whitespace and mapped
    back to exact source offsets. Overlapping chunks search from the previous
    chunk start, allowing the next match to begin before the previous match ends.
    """
    normalized_source, starts, ends = _normalized_map(source)
    compact_source = None
    result = []
    cursor = 0
    for chunk in chunk_texts:
        normalized_chunk, _, _ = _normalized_map(chunk)
        found = normalized_source.find(normalized_chunk, cursor) if normalized_chunk else -1
        if found < 0 and normalized_chunk:
            found = normalized_source.find(normalized_chunk)
        if found >= 0:
            end = found + len(normalized_chunk)
            result.append((starts[found], ends[end - 1]))
            cursor = found + 1
        else:
            # Underthesea can split adjacent sentences with no source space.
            # Chunkers add a space on join, so compare nonspace characters.
            from bisect import bisect_left
            if compact_source is None:
                compact_source = _normalized_map(source, compact=True)
            content, content_starts, content_ends = compact_source
            compact_chunk = "".join(chunk.split())
            source_cursor = starts[cursor] if cursor < len(starts) else len(source)
            compact_start = content.find(compact_chunk, bisect_left(content_starts, source_cursor))
            if compact_start < 0:
                compact_start = content.find(compact_chunk)
            if not compact_chunk or compact_start < 0:
                result.append((None, None))
                continue
            left = content_starts[compact_start]
            right = content_ends[compact_start + len(compact_chunk) - 1]
            result.append((left, right))
            cursor = bisect_left(starts, left + 1)
    return result
