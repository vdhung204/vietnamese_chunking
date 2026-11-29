"""Length and preprocessing settings for reproducible chunking runs."""

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ChunkingConfig:
    minimum: int = 120
    target: int = 180
    maximum: int = 240
    length_unit: str = "whitespace"
    sentence_splitter: str = "regex"
    risk_weight: float | None = None

    def __post_init__(self):
        if not (0 < self.minimum < self.target < self.maximum):
            raise ValueError("Require 0 < minimum < target < maximum")
        if self.length_unit not in {"whitespace", "encoder_tokens"}:
            raise ValueError("length_unit must be 'whitespace' or 'encoder_tokens'")
        if self.sentence_splitter not in {"regex", "underthesea"}:
            raise ValueError("sentence_splitter must be 'regex' or 'underthesea'")
        if self.risk_weight is not None and (not math.isfinite(self.risk_weight) or self.risk_weight < 0):
            raise ValueError("risk_weight must be finite and nonnegative")


LEGACY_CHUNKING_CONFIG = ChunkingConfig()


def count_length(text: str, config: ChunkingConfig, encoder=None) -> int:
    """Count a complete string; token counts are never summed sentence-wise."""
    if config.length_unit == "whitespace":
        return len(text.split())
    if encoder is None:
        from encoder import get_default_encoder
        encoder = get_default_encoder()
    return encoder.content_token_count(text)
