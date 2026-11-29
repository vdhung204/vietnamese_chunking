"""Source-specific evidence coverage, scored only AFTER retrieval."""

import unicodedata
from collections import defaultdict
from functools import lru_cache

from src.tokenizer_measurement import untruncated_backend


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def contains_evidence(chunk, question):
    if chunk['document_id'] != question['document_id']:
        return False
    if 'evidence_spans' in question:
        left, right = chunk.get('source_start'), chunk.get('source_end')
        return left is not None and right is not None and all(
            left <= start < end <= right for start, end in question['evidence_spans']
        )
    evidence = normalize(question['gold_evidence'])
    return bool(evidence) and evidence in normalize(chunk['text'])


def validate_benchmark(documents, questions):
    if not documents or not questions:
        raise ValueError("Benchmark requires documents and questions")
    sources = {}
    for doc in documents:
        if not isinstance(doc['id'], str) or not doc['id'] or doc['id'] in sources or not doc['text'].strip():
            raise ValueError("Invalid or duplicate document")
        sources[doc['id']] = doc['text']
    seen = set()
    for question in questions:
        if not question['id'] or question['id'] in seen or not question['question'].strip():
            raise ValueError("Invalid or duplicate question")
        seen.add(question['id'])
        source = sources.get(question['document_id'])
        spans = question.get('evidence_spans')
        invalid_spans = 'evidence_spans' in question and (
            not spans or any(
                len(span) != 2 or any(type(offset) is not int for offset in span)
                or not 0 <= span[0] < span[1] <= len(source or '')
                or not (source or '')[span[0]:span[1]].strip()
                for span in spans
            )
        )
        if source is None or invalid_spans or not contains_evidence(
            dict(document_id=question['document_id'], text=source,
                 source_start=0, source_end=len(source)), question
        ):
            raise ValueError(f"Evidence absent from labeled source: {question['id']}")


def evaluate_retrieval(questions, rankings, chunks, documents=None):
    if not questions or len(questions) != len(rankings):
        raise ValueError("Nonempty questions and aligned rankings required")
    document_map = ({doc['id']: doc['text'] for doc in documents}
                    if isinstance(documents, list) else documents or {})
    by_document = defaultdict(list)
    for chunk in chunks:
        by_document[chunk['document_id']].append(chunk)
    details = []
    for question, ranked in zip(questions, rankings):
        top_five = ranked[:5]
        first_rank = next((i for i, chunk in enumerate(top_five, 1)
                           if contains_evidence(chunk, question)), None)
        preserved = any(contains_evidence(chunk, question) for chunk in by_document[question['document_id']])
        details.append(dict(
            question_id=question['id'], question=question['question'],
            document_id=question['document_id'], gold_evidence=question['gold_evidence'],
            hit_at_3=first_rank is not None and first_rank <= 3,
            hit_at_5=first_rank is not None,
            reciprocal_rank_at_5=1 / first_rank if first_rank else 0.,
            evidence_preserved=preserved,
            failure_reason=None if first_rank else ('ranking_miss' if preserved else 'evidence_split'),
            context_words=sum(len(chunk['text'].split()) for chunk in top_five),
            retrieved=top_five))
    count = len(details)
    ranking_misses = sum(d['evidence_preserved'] and not d['hit_at_5'] for d in details)
    split_count = sum(
        not detail['evidence_preserved']
        and evidence_covered_by_chunks(question, by_document[question['document_id']], document_map,
                                       require_multiple=True) is True
        for detail, question in zip(details, questions)
    )
    return dict(
        recall_at_3=sum(d['hit_at_3'] for d in details) / count,
        recall_at_5=sum(d['hit_at_5'] for d in details) / count,
        mrr_at_5=sum(d['reciprocal_rank_at_5'] for d in details) / count,
        evidence_preservation_rate=sum(d['evidence_preserved'] for d in details) / count,
        evidence_split_rate=split_count / count,
        ranking_miss_rate=ranking_misses / count,
        average_retrieved_chunks=sum(len(ranking[:5]) for ranking in rankings) / count,
        mean_context_words=sum(d['context_words'] for d in details) / count,
        details=details)


class ContextBudgetTokenizer:
    """Fixed tokenizer used for context budgets, independent of method."""

    def __init__(self, tokenizer, name: str):
        self.tokenizer = tokenizer
        self.name = name
        self._backend = untruncated_backend(tokenizer)
        self.count = lru_cache(maxsize=4096)(self.count)

    @classmethod
    def from_pretrained(cls, name: str, revision: str | None = None):
        from transformers import AutoTokenizer
        return cls(AutoTokenizer.from_pretrained(name, revision=revision), name)

    def _ids(self, text: str, *, add_special_tokens: bool):
        if self._backend is not None:
            return self._backend.encode(text, add_special_tokens=add_special_tokens).ids
        return self.tokenizer.encode(text, add_special_tokens=add_special_tokens)

    def count(self, text: str) -> int:
        return len(self._ids(text, add_special_tokens=True))

    def count_context(self, chunks) -> int:
        return self.count(_context_text(chunks))


def _context_text(chunks):
    return "\n\n".join(chunk['text'] for chunk in chunks)


def _truncate_to_budget(chunks, candidate, tokenizer, budget):
    ids = tokenizer._ids(candidate['text'], add_special_tokens=False)
    for size in range(len(ids), -1, -1):
        text = tokenizer.tokenizer.decode(
            ids[:size], skip_special_tokens=True, clean_up_tokenization_spaces=False
        ).strip()
        if not text:
            continue
        # Decoding token IDs may rewrite formatting, so partial chunks cannot
        # claim the source offsets of their original full chunk.
        partial = dict(candidate, text=text, truncated_for_context_budget=True,
                       source_start=None, source_end=None)
        trial = chunks + [partial]
        if tokenizer.count(_context_text(trial)) <= budget:
            return trial
    return chunks


def select_context(ranking, budget: int, tokenizer: ContextBudgetTokenizer,
                   policy: str = 'stop_before_overflow'):
    """Select ranked chunks without looking at gold evidence."""
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
        raise ValueError('budget must be a positive integer')
    if policy not in {'stop_before_overflow', 'skip_overflow', 'truncate_last_chunk'}:
        raise ValueError('Unknown context overflow policy')
    selected = []
    selected_cost = 0
    count_context = getattr(tokenizer, "count_context", None)
    for candidate in ranking:
        trial = selected + [candidate]
        cost = count_context(trial) if count_context else tokenizer.count(_context_text(trial))
        if cost <= budget:
            selected = trial
            selected_cost = cost
            continue
        if policy == 'skip_overflow':
            continue
        if policy == 'truncate_last_chunk':
            selected = _truncate_to_budget(selected, candidate, tokenizer, budget)
            selected_cost = tokenizer.count(_context_text(selected)) if selected else 0
        break
    context = _context_text(selected)
    actual_cost = tokenizer.count(context) if selected else 0
    if actual_cost != selected_cost:
        raise ValueError("Trial context count differs from full joined-text tokenization")
    return selected, context, actual_cost


def _evidence_span(question, documents):
    start = question.get('evidence_start')
    end = question.get('evidence_end')
    if isinstance(start, int) and isinstance(end, int) and end >= start:
        return start, end
    text = (documents or {}).get(question['document_id'])
    if text is None:
        return None
    start = text.find(question['gold_evidence'])
    return (start, start + len(question['gold_evidence'])) if start >= 0 else None


def evidence_covered_by_chunks(question, chunks, documents=None, *, require_multiple=False):
    """Check source-offset union coverage, including evidence split across chunks."""
    if isinstance(documents, list):
        documents = {doc['id']: doc['text'] for doc in documents}
    spans = question.get('evidence_spans')
    if spans is None:
        span = _evidence_span(question, documents)
        if span is None:
            return None
        spans = [span]
    source = (documents or {}).get(question['document_id'])
    intervals = []
    for chunk in chunks:
        if chunk.get('document_id') != question['document_id']:
            continue
        left, right = chunk.get('source_start'), chunk.get('source_end')
        if isinstance(left, int) and isinstance(right, int):
            intervals.append((left, right))
    intervals.sort()
    covered = all(_span_covered(start, end, intervals, source) for start, end in spans)
    if covered and require_multiple:
        return not any(all(left <= start < end <= right for start, end in spans)
                       for left, right in intervals)
    return covered


def _span_covered(start, end, intervals, source):
    covered = start
    for left, right in intervals:
        if right <= covered:
            continue
        if left >= end:
            break
        if left > covered:
            gap = source[covered:left] if source is not None else ""
            if not gap or not gap.isspace():
                return False
        covered = right
        if covered >= end:
            return True
    return source is not None and source[covered:end].isspace()


def evaluate_context_budgets(questions, rankings, chunks, tokenizer,
                             budgets=(400, 800), policies=('stop_before_overflow',),
                             documents=None, *, retain_context=True):
    """Report historical single-chunk recall and separate multi-chunk coverage."""
    if len(questions) != len(rankings) or not questions:
        raise ValueError('Nonempty questions and aligned full-corpus rankings required')
    document_map = ({doc['id']: doc['text'] for doc in documents}
                    if isinstance(documents, list) else documents or {})
    results = []
    for budget in budgets:
        if budget < 1:
            raise ValueError('Context budgets must be positive')
        for policy in policies:
            details = []
            for question, ranking in zip(questions, rankings):
                selected, context, actual_tokens = select_context(ranking, budget, tokenizer, policy)
                if actual_tokens > budget:
                    raise RuntimeError(f"Selected context exceeds budget for {question['id']}")
                matched = next((chunk for chunk in selected if contains_evidence(chunk, question)), None)
                covered = evidence_covered_by_chunks(question, selected, document_map)
                hit_rank = (next((i for i, chunk in enumerate(ranking, 1)
                                 if chunk['chunk_id'] == matched['chunk_id']), None)
                            if matched is not None else None)
                details.append(dict(
                    question_id=question['id'],
                    evidence_recall_single_chunk=matched is not None,
                    first_evidence_rank=hit_rank,
                    complete_evidence_coverage=covered,
                    multi_chunk_evidence_coverage=covered is True and matched is None,
                    actual_context_tokens=actual_tokens,
                    selected_chunk_count=len(selected),
                    selected_chunk_ids=[chunk.get('chunk_id') for chunk in selected],
                    **({"context": context} if retain_context else {}),
                ))
            count = len(details)
            results.append(dict(
                budget=budget,
                policy=policy,
                budget_tokenizer=tokenizer.name,
                evidence_recall_single_chunk=sum(d['evidence_recall_single_chunk'] for d in details) / count,
                complete_evidence_coverage_rate=(
                    sum(d['complete_evidence_coverage'] is True for d in details) / count
                ),
                multi_chunk_evidence_coverage_rate=(
                    sum(d['multi_chunk_evidence_coverage'] is True for d in details) / count
                ),
                mean_actual_context_tokens=sum(d['actual_context_tokens'] for d in details) / count,
                context_budget_utilization=(
                    sum(d['actual_context_tokens'] for d in details) / count / budget
                ),
                average_retrieved_chunks=sum(d['selected_chunk_count'] for d in details) / count,
                hits_past_five=sum((d['first_evidence_rank'] or 0) > 5 for d in details),
                details=details,
            ))
    return results
