"""Export an annotated example from the existing Vietnamese natural-relation corpus."""

import argparse
from functools import partial
from html import escape
from pathlib import Path

from evaluation.review_benchmark import FINAL_CONFIG, _prime_sentences, _write_json
from evaluation.review_datasets import BENCHMARK, read_json, sha256
from evaluation.summarize_budget_sensitivity import write_csv
from evaluation.trace_risk_penalty import trace_document

from chunking_config import ChunkingConfig
from encoder import EncoderConfig, SentenceEncoder
from evaluation.compare_rag import _chunker_list
from rag.embedder import SharedEmbedder
from rag.rag_pipeline import RAGPipeline
from semantic_chunker import semantic_chunk
from semantic_similarity import calculate_semantic_similarity, configure_encoder
from sentence_splitter import split_sentences


SOURCE = BENCHMARK / "natural_relations/documents.json"
EXAMPLE = "econometrics-data"
FIXED = "Proposed with Fixed Overlap 1"


def svg(document, rows):
    """Draw all chunk ranges against one source-character axis."""
    methods = list(dict.fromkeys(row["method"] for row in rows))
    total = len(document["text"])
    width = 1240
    origin, track = 300, 900
    height = 138 + 64 * len(methods)
    body = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
        '<title id="title">Đối chiếu biên chunk trên đoạn Kinh Tế Lượng</title>',
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
        '<g font-family="Arial, sans-serif" fill="#18324b">',
        '<text x="24" y="33" font-size="23" font-weight="bold">'
        'Biên chunk trên cùng đoạn tiếng Việt</text>',
        '<rect x="26" y="48" width="20" height="12" fill="#175a82"/>',
        '<text x="53" y="59" font-size="14">Phần core</text>',
        '<rect x="166" y="48" width="20" height="12" fill="#e8a641"/>',
        '<text x="193" y="59" font-size="14">Phần overlap của chunk tiếp theo</text>',
        '<text x="481" y="59" font-size="14">Nhãn trên thanh là độ dài chunk đầy đủ (token)</text>',
    ]

    def x(offset):
        return origin + track * offset / total

    for offset in (0, total // 4, total // 2, 3 * total // 4, total):
        tick = x(offset)
        body.extend([
            f'<line x1="{tick:.2f}" x2="{tick:.2f}" y1="90" y2="{height-28}" stroke="#dbe3eb"/>',
            f'<text x="{tick:.2f}" y="83" font-size="12" text-anchor="middle">{offset}</text>',
        ])
    for index, method in enumerate(methods):
        y = 105 + 64 * index
        body.append(f'<text x="24" y="{y+20}" font-size="15">{escape(method)}</text>')
        for row in (r for r in rows if r["method"] == method):
            start, end = x(row["core_start"]), x(row["core_end"])
            overlap = x(row["source_start"])
            span = end - start
            body.append(f'<rect x="{start:.2f}" y="{y}" width="{span:.2f}" height="28" '
                        'fill="#175a82" stroke="#ffffff" stroke-width="1"/>')
            if overlap < start:
                body.append(f'<rect x="{overlap:.2f}" y="{y+31}" width="{start-overlap:.2f}" '
                            'height="7" fill="#e8a641"/>')
            if span >= 48:
                body.append(f'<text x="{(start+end)/2:.2f}" y="{y+19}" font-size="13" '
                            f'text-anchor="middle" fill="#ffffff">{row["complete_tokens"]}</text>')
    body.extend([
        '<text x="1200" y="441" text-anchor="end" font-size="13">Vị trí ký tự trong đoạn nguồn</text>',
        "</g></svg>",
    ])
    return "\n".join(body) + "\n"


def example_markdown(document, rows):
    def label(value):
        return "—" if value is None else f"{value:.4f}"

    lines = [
        "# Ví dụ phân đoạn trên cùng một văn bản tiếng Việt", "",
        "Đoạn Kinh Tế Lượng được lấy từ corpus tự nhiên đã lưu để minh họa kích thước, biên và overlap.",
        f"[Học liệu mở VOER]({document['source_url']})", "",
        "![So sánh biên chunk](chunk_boundaries.svg)", "",
        "Offset là vị trí ký tự Python, dạng nửa mở. Cột biên ghi điểm kết thúc core. "
        "Độ dài đầy đủ gồm overlap và đo bằng content token E5-small. "
        "Các điểm tại biên chỉ áp dụng cho hai biến thể Proposed. "
        "Điểm trong ngoặc ở nhánh semantic drop chỉ là giá trị tham chiếu của bộ chấm có trọng số. "
        "Dấu — dùng cho trường không áp dụng.", "",
        "| Phương pháp | Chunk | Span đầy đủ | Biên core | Token core | Token đầy đủ | "
        "Semantic Score | Size Score | Overlap (câu) | Nhánh |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        semantic, size = (label(r[key]) for key in ("semantic_score", "size_score"))
        if r["branch"] == "semantic_drop_only":
            semantic, size = f"({semantic})", f"({size})"
        lines.append(f"| {r['method']} | {r['chunk_number']} | [{r['source_start']}, {r['source_end']}) "
                     f"| {r['core_end']} | {r['core_tokens']} | {r['complete_tokens']} | {semantic} | "
                     f"{size} | {r['overlap_sentences']} | {r['branch']} |")
    for r in rows:
        lines.extend(["", f"### {r['method']} · chunk {r['chunk_number']}", ""])
        if r["overlap_text"]:
            overlap = " ".join(r["overlap_text"].split())
            lines.extend([f"Phần lặp từ chunk trước: **{overlap}**", ""])
        lines.extend(f"> {line}" if line else ">" for line in r["text"].splitlines())
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error("Choose a new output directory")
    import torch
    torch.set_num_threads(5)
    saved = read_json(FINAL_CONFIG)
    config = ChunkingConfig(**saved["chunking"])
    encoder = SentenceEncoder(EncoderConfig(**saved["encoder"], device="cpu", batch_size=16,
                                             cache_size=20000, overflow_policy=saved["overflow_policy"]))
    configure_encoder(encoder)
    document = next(doc for doc in read_json(SOURCE) if doc["id"] == EXAMPLE)
    _prime_sentences([document], encoder, config.sentence_splitter)
    trace = trace_document(document["text"], config, encoder)
    boundaries = {}
    for step in trace["steps"]:
        if 0.0 not in step["actual_gammas"]:
            continue
        for row in step["candidates"]:
            if row["selected_gamma_0"]:
                boundaries[row["source_boundary"]] = row | {"branch": step["branch"]}

    methods = _chunker_list(("proposed", "fixed180", "maxmin", "paragraph"), config, encoder, None)
    methods.append((FIXED, partial(semantic_chunk, config=config, encoder=encoder, fixed_overlap=1)))
    dynamic_names = {"Proposed", FIXED}
    rows = []
    for name, chunker in methods:
        pipeline = RAGPipeline(chunker, SharedEmbedder(encoder=encoder)).index_documents([document])
        if name in dynamic_names and [c["core_end"] for c in pipeline.chunks] != trace["core_ends_gamma_0"]:
            raise ValueError(f"Overlap variant changed core cuts: {name}")
        for index, chunk in enumerate(pipeline.chunks, 1):
            end = chunk["core_end"]
            if end is None:
                raise ValueError(f"Cannot align illustrative chunk: {name}/{index}")
            final = index == len(pipeline.chunks)
            boundary = boundaries[end] if name in dynamic_names and not final else {}
            similarity = (calculate_semantic_similarity(boundary["left_sentence"], boundary["right_sentence"])
                          if boundary else None)
            rows.append({
                "method": name, "chunk_number": index, "is_final_chunk": final,
                **{key: chunk[key] for key in ("source_start", "source_end", "core_start", "core_end")},
                "core_tokens": chunk["core_content_tokens"], "complete_tokens": chunk["complete_content_tokens"],
                "encoder_input_tokens": chunk["encoder_input_tokens"], "semantic_score": boundary.get("semantic_score"),
                "size_score": boundary.get("size_score"), "raw_semantic_drop": boundary.get("raw_semantic_drop"),
                "cross_boundary_cosine": similarity,
                "weighted_score": boundary.get("final_gamma_0") if boundary.get("branch") == "weighted_argmax" else None,
                "branch": "document_end" if final else boundary.get("branch", "method_specific"),
                "overlap_sentences": len(split_sentences(chunk["overlap_text"], config.sentence_splitter)),
                "overlap_text": chunk["overlap_text"], "text": chunk["text"],
            })
    if encoder.statistics()["actual_truncation_count"]:
        raise ValueError("The illustrative run truncated encoder inputs")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    _write_json(args.output_dir / "chunks.json", {
        "document": document, "source_sha256": sha256(SOURCE), "config_sha256": sha256(FINAL_CONFIG),
        "risk_weight": config.risk_weight, "encoder": encoder.provenance(), "chunks": rows,
    })
    write_csv(args.output_dir / "chunks.csv", rows)
    for filename, content in (("chunk_boundaries.svg", svg(document, rows)),
                              ("chunk_example.md", example_markdown(document, rows))):
        with (args.output_dir / filename).open("x", encoding="utf-8") as output:
            output.write(content)


if __name__ == "__main__":
    main()
