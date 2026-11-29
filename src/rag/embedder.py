"""Shared document/query embedding adapter for one experiment encoder."""

from encoder import LEGACY_MODEL, SentenceEncoder, get_default_encoder

MODEL_NAME = LEGACY_MODEL


class SharedEmbedder:
    def __init__(self, model=None, *, encoder: SentenceEncoder | None = None):
        self.encoder = encoder
        self.model = model
        if self.encoder is None and model is None:
            self.encoder = get_default_encoder()
        if self.encoder is not None:
            self.model = self.encoder.model

    def encode_texts(self, texts):
        if self.encoder is not None:
            return self.encoder.encode_documents(
                texts, show_progress_bar=False
            )
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def encode_queries(self, texts):
        if self.encoder is not None:
            return self.encoder.encode_queries(texts, show_progress_bar=False)
        return self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

    def encode_query(self, query):
        return self.encode_queries([query])[0]

    def count_document_input_tokens(self, text):
        if self.encoder is None:
            return None
        return self.encoder.input_token_count(text, "passage")
