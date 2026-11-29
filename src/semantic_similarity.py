"""Semantic similarity backed by the experiment's shared configurable encoder."""

from functools import lru_cache

from sentence_transformers.util import cos_sim

from encoder import EncoderConfig, SentenceEncoder, get_default_encoder, set_default_encoder


class _ModelProxy:
    """Compatibility facade for existing code that imports ``model``."""

    def encode(self, *args, **kwargs):
        return get_default_encoder().encode(*args, **kwargs)

    def to(self, device):
        encoder = get_default_encoder()
        encoder.to(device)
        return self

    def __getattr__(self, name):
        return getattr(get_default_encoder().model, name)


model = _ModelProxy()


def configure_encoder(encoder: SentenceEncoder | None = None,
                      config: EncoderConfig | None = None) -> SentenceEncoder:
    """Set one encoder for semantic chunking and retrieval in this process."""
    if encoder is None:
        encoder = SentenceEncoder(config or EncoderConfig())
    set_default_encoder(encoder)
    _encode_sentence.cache_clear()
    return encoder


@lru_cache(maxsize=512)
def _encode_sentence(sentence: str):
    """Compatibility cache; the encoder also provides a role-aware LRU cache."""
    return model.encode(sentence, convert_to_tensor=True, role="similarity")


def calculate_semantic_similarity(left_sentence: str, right_sentence: str) -> float:
    if not left_sentence or not right_sentence:
        return 0.0
    left_embedding = _encode_sentence(left_sentence)
    right_embedding = _encode_sentence(right_sentence)
    return cos_sim(left_embedding, right_embedding).item()


def calculate_semantic_similarity_drop(s1: str, s2: str, s3: str, s4: str) -> float:
    sim_before = calculate_semantic_similarity(s1, s2)
    sim_cross = calculate_semantic_similarity(s2, s3)
    sim_after = calculate_semantic_similarity(s3, s4)
    return (sim_before + sim_after) / 2 - sim_cross
