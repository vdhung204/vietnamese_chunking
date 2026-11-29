"""One indexing/retrieval/generation pipeline for all injected chunkers."""

from time import perf_counter

from .retriever import CosineRetriever
from chunk_spans import align_chunk_spans
from evaluation.rag_retrieval import build_rag_prompt


class RAGPipeline:
    def __init__(self, chunker, embedder, llm=None):
        self.chunker = chunker
        self.embedder = embedder
        self.llm = llm
        self.retriever = None

    def index_documents(self, documents):
        chunks = []
        seen = set()
        self.overflow_split_chunks = 0
        self.overflow_split_segments = 0
        self.original_chunk_overflow_count = 0
        start = perf_counter()
        for document in documents:
            doc_id = document['id']
            if doc_id in seen or not document['text'].strip():
                raise ValueError("Documents require unique IDs and nonempty text")
            seen.add(doc_id)
            output = self.chunker(document['text'])
            if not isinstance(output, list) or not output or any(
                not isinstance(chunk, str) or not chunk.strip() for chunk in output
            ):
                raise ValueError("Chunker must return nonempty list[str] for nonempty text")
            expanded = []
            encoder = getattr(self.embedder, 'encoder', None)
            for original_index, text in enumerate(output):
                input_length = (encoder.input_token_count(text, 'passage')
                                if encoder is not None else None)
                overlong = (input_length is not None and input_length > encoder.max_seq_length)
                self.original_chunk_overflow_count += int(overlong)
                if overlong and encoder.config.overflow_policy == 'split':
                    pieces = encoder.split_overflow_text(text, 'passage')
                    self.overflow_split_chunks += 1
                    self.overflow_split_segments += len(pieces)
                    for split_index, (piece, local_start, local_end) in enumerate(pieces):
                        expanded.append(dict(
                            text=piece,
                            original_index=original_index,
                            split_index=split_index,
                            split_count=len(pieces),
                            parent_token_length=input_length,
                            local_start=local_start,
                            local_end=local_end,
                        ))
                else:
                    expanded.append(dict(
                        text=text,
                        original_index=original_index,
                        split_index=None,
                        split_count=1,
                        parent_token_length=input_length,
                        local_start=0,
                        local_end=len(text),
                    ))
            expanded_texts = [item['text'] for item in expanded]
            spans = align_chunk_spans(document['text'], expanded_texts)
            previous_end = None
            for output_index, (item, span) in enumerate(zip(expanded, spans)):
                text = item['text']
                source_start, source_end = span
                if source_start is not None and source_end is not None:
                    core_start = (max(source_start, previous_end)
                                  if previous_end is not None and source_start < previous_end
                                  else source_start)
                    core_text = document['text'][core_start:source_end].strip()
                    overlap_text = document['text'][source_start:min(source_end, previous_end)] \
                        if previous_end is not None and source_start < previous_end else ''
                    previous_end = max(previous_end or source_end, source_end)
                else:
                    core_text = text
                    overlap_text = ''
                parent_id = f"{doc_id}:{item['original_index']}"
                chunk_id = (parent_id if item['split_index'] is None
                            else f"{parent_id}:overflow{item['split_index']}")
                chunk = dict(document_id=doc_id, chunk_id=chunk_id,
                             chunk_index=output_index, text=text,
                             source_start=source_start, source_end=source_end,
                             core_start=core_start if source_start is not None else None,
                             core_end=source_end,
                             overlap_characters=len(overlap_text),
                             overlap_text=overlap_text,
                             overflow_split=item['split_index'] is not None,
                             overflow_parent_chunk_id=parent_id if item['split_index'] is not None else None,
                             overflow_split_index=item['split_index'],
                             overflow_split_count=item['split_count'],
                             original_chunk_encoder_tokens=item['parent_token_length'])
                if hasattr(self.embedder, 'count_document_input_tokens'):
                    chunk['encoder_input_tokens'] = self.embedder.count_document_input_tokens(text)
                    chunk['complete_content_tokens'] = self.embedder.encoder.content_token_count(text) \
                        if getattr(self.embedder, 'encoder', None) is not None else len(text.split())
                    chunk['core_content_tokens'] = self.embedder.encoder.content_token_count(core_text) \
                        if getattr(self.embedder, 'encoder', None) is not None else len(core_text.split())
                chunks.append(chunk)
        self.chunking_time = perf_counter() - start
        start = perf_counter()
        if not chunks:
            raise ValueError("Cannot index an empty corpus")
        embeddings = self.embedder.encode_texts([chunk['text'] for chunk in chunks])
        self.retriever = CosineRetriever(chunks, embeddings)
        self.embedding_time = perf_counter() - start
        self.chunks = chunks
        return self

    def retrieve(self, question, top_k=5):
        if self.retriever is None:
            raise RuntimeError("Call index_documents first")
        return self.retriever.retrieve_vectors(
            [self.embedder.encode_query(question)], top_k)[0]

    def answer(self, question, top_k=5):
        if self.llm is None:
            raise RuntimeError("Configure a shared LLMClient before generating answers")
        retrieved = self.retrieve(question, top_k)
        prompt = build_rag_prompt(question, retrieved)
        return dict(answer=self.llm.generate(prompt), prompt=prompt, retrieved=retrieved)
