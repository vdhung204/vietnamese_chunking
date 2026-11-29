"""Exact joined-context counting shortcut for the pinned E5 review backend."""

from functools import lru_cache
from hashlib import sha256

from evaluation.evaluate_retrieval import ContextBudgetTokenizer


# The effective Transformers backend differs from tokenizer.json on disk.
# The pinned backend uses the grapheme-wise Precompiled normalizer, then
# WhitespaceSplit, Metaspace (prepend always) and Unigram. The two LFs form
# independent graphemes and normalize to whitespace. Each whitespace-delimited
# piece is encoded independently, with exactly two special tokens per sequence.
BACKEND_SHA256 = "4d8a79a67ac852eb6c52fb5e09bbf720f0e221ff242e8f83ebe4238c0a4c8a43"


class ReviewBudgetTokenizer(ContextBudgetTokenizer):
    def __init__(self, tokenizer, name):
        super().__init__(tokenizer, name)
        import tokenizers

        self.additive = (
            tokenizers.__version__ == "0.23.3" and self._backend is not None
            and sha256(self._backend.to_str().encode()).hexdigest() == BACKEND_SHA256
        )
        self._content_cost = lru_cache(maxsize=8192)(self._content_cost)

    def _content_cost(self, text):
        # Literal added tokens use a separate segmentation path. Also avoid
        # a CR immediately before the first LF, which forms one grapheme.
        if any(marker in text for marker in ("<s>", "</s>", "<pad>", "<unk>", "<mask>")) or text.endswith("\r"):
            return None
        return self.count(text) - 2

    def count_context(self, chunks):
        if self.additive:
            costs = [self._content_cost(chunk["text"]) for chunk in chunks]
            if None not in costs:
                return 2 + sum(costs)
        return super().count_context(chunks)
