"""Prepare retrieval inputs from the versioned review corpora."""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata
from zipfile import ZipFile

from sentence_splitter import split_sentence_spans


BENCHMARK = Path(__file__).resolve().parents[1] / "data/benchmark"
XQUAD = BENCHMARK / "xquad_vi"
MLQA_MEMBER = "MLQA_V1/test/test-context-vi-question-vi.json"
MLQA_SHA256 = "4783e233c1811e788cfeb48e40a1e64670f17c2856c5b87c1e5b0fb1b076c098"
STRESS = BENCHMARK / "linked_clauses.json"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def from_xquad(view):
    files = [XQUAD / view / "test" / name for name in ("documents.json", "questions.json")]
    return (*map(read_json, files), {"source_sha256": {path.name: sha256(path) for path in files}})


def from_stress():
    documents, questions = [], []
    for case in read_json(STRESS):
        text = "\n\n".join(case["paragraphs"])
        documents.append({"id": case["id"], "text": text})
        spans = []
        cursor = 0
        for clause in case["evidence"]:
            start = text.index(clause, cursor)
            cursor = start + len(clause)
            spans.append([start, cursor])
        questions.append({
            "id": case["id"], "document_id": case["id"], "question": case["question"],
            "family": case["family"], "layout": case["layout"], "evidence_spans": spans,
            "gold_evidence": text[spans[0][0]:spans[-1][1]],
        })
    return documents, questions, {"source_sha256": sha256(STRESS), "source": STRESS.name}


def _normalized(text):
    return re.sub(r"[^\w]+|_", "", unicodedata.normalize("NFKC", text).casefold())


def from_mlqa(path, size=1000, skip=300):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            payload = archive.read(MLQA_MEMBER)
    else:
        payload = path.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if checksum != MLQA_SHA256:
        raise ValueError(f"MLQA Vietnamese test file has an unexpected SHA-256: {checksum}")
    historical = read_json(XQUAD / "source/xquad.vi.json")["data"]
    historical_titles = {_normalized(article["title"]) for article in historical}
    historical_paragraphs = [p for article in historical for p in article["paragraphs"]]
    historical_texts = {_normalized(p["context"]) for p in historical_paragraphs}
    historical_questions = {_normalized(q["question"])
                            for p in historical_paragraphs for q in p["qas"]}
    candidates = {}
    excluded = Counter()
    for article in json.loads(payload)["data"]:
        for paragraph in article["paragraphs"]:
            key = _normalized(paragraph["context"])
            if _normalized(article["title"]) in historical_titles or key in historical_texts:
                excluded["matching_title_or_context"] += 1
            elif any(_normalized(q["question"]) in historical_questions for q in paragraph["qas"]):
                excluded["matching_question"] += 1
            elif key in candidates:
                excluded["normalized_duplicate_context"] += 1
            else:
                candidates[key] = paragraph
    ordered = sorted(candidates, key=lambda key: hashlib.sha256(
        ("chunking-review-mlqa-v1|" + key).encode("utf-8")).digest())
    documents, questions = [], []
    for index, key in enumerate(ordered[skip:skip + size if size else None]):
        paragraph = candidates[key]
        text = paragraph["context"]
        doc_id = f"mlqa-vi-{index:04d}"
        documents.append({"id": doc_id, "text": text})
        sentences = split_sentence_spans(text, "underthesea")
        for question in paragraph["qas"]:
            answer = question["answers"][0]
            start = answer["answer_start"]
            end = start + len(answer["text"])
            if text[start:end] != answer["text"]:
                raise ValueError(f"Invalid official MLQA answer offset: {question['id']}")
            covering = [span for span in sentences if span.start < end and span.end > start]
            if not covering or covering[0].start > start or covering[-1].end < end:
                raise ValueError(f"Sentence offsets do not cover MLQA answer: {question['id']}")
            left, right = covering[0].start, covering[-1].end
            questions.append({
                "id": question["id"], "document_id": doc_id, "question": question["question"],
                "gold_evidence": text[left:right], "evidence_start": left, "evidence_end": right,
            })
    return documents, questions, {
        "source_sha256": checksum, "available_unique_contexts": len(candidates),
        "excluded": dict(excluded), "skipped_preview_contexts": skip,
        "selection": "SHA-256 order over normalized, XQuAD-disjoint MLQA test contexts",
    }
