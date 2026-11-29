"""Configurable shared SentenceTransformer encoder with explicit overflow checks."""

from collections import Counter, OrderedDict, namedtuple
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import RLock
from typing import Literal

import numpy as np

from tokenizer_measurement import untruncated_backend


LEGACY_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
E5_BASE_MODEL = "intfloat/multilingual-e5-base"
E5_SMALL_MODEL = "intfloat/multilingual-e5-small"
BGE_M3_MODEL = "BAAI/bge-m3"


@dataclass(frozen=True)
class EncoderConfig:
    model_name: str = LEGACY_MODEL
    revision: str | None = None
    device: str = "auto"
    batch_size: int = 32
    max_seq_length: int | None = None
    overflow_policy: Literal["error", "truncate", "split", "pool"] = "error"
    cache_size: int = 8192
    query_prefix: str | None = None
    passage_prefix: str | None = None
    similarity_prefix: str | None = None

    def __post_init__(self):
        if self.device not in {"auto", "cpu", "cuda"} and not self.device.startswith("cuda:"):
            raise ValueError("device must be auto, cpu, cuda, or cuda:N")
        if self.batch_size < 1:
            raise ValueError("batch_size must be positive")
        if self.max_seq_length is not None and self.max_seq_length < 2:
            raise ValueError("max_seq_length must be at least 2")
        if self.overflow_policy not in {"error", "truncate", "split", "pool"}:
            raise ValueError("overflow_policy must be 'error', 'truncate', 'split', or 'pool'")
        if self.cache_size < 0:
            raise ValueError("cache_size must be nonnegative")

    def prefix_for(self, role: str) -> str:
        if role not in {"query", "passage", "similarity"}:
            raise ValueError(f"Unknown encoder role: {role}")
        explicit = getattr(self, f"{role}_prefix")
        if explicit is not None:
            return explicit
        if self.model_name.startswith("intfloat/multilingual-e5-"):
            return {"query": "query: ", "passage": "passage: ",
                    "similarity": "query: "}[role]
        return ""


class EncoderOverflowError(ValueError):
    """Raised before model inference when an input exceeds the active window."""


_CacheInfo = namedtuple("CacheInfo", "hits misses maxsize currsize")


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        if requested.startswith("cuda"):
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError(f"CUDA requested ({requested}) but torch.cuda.is_available() is false")
        return requested
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class SentenceEncoder:
    """One model/tokenizer shared by chunking and retrieval in an experiment."""

    def __init__(self, config: EncoderConfig | None = None, *, model=None, tokenizer=None):
        self.config = config or EncoderConfig()
        self.device = _resolve_device(self.config.device)
        if model is None:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(
                self.config.model_name,
                revision=self.config.revision,
                device=self.device,
            )
        self.model = model
        self.tokenizer = tokenizer or self._find_tokenizer(model)
        self._measurement_backend = untruncated_backend(self.tokenizer)
        native_max = self._find_max_length(model)
        if native_max is None:
            if tokenizer is None:
                raise ValueError("Could not inspect the encoder's actual maximum sequence length")
            native_max = getattr(tokenizer, "model_max_length", None)
        if native_max is None or native_max > 1_000_000:
            raise ValueError("Encoder/tokenizer does not expose a usable maximum sequence length")
        if self.config.max_seq_length is not None:
            if self.config.max_seq_length > native_max:
                raise ValueError(
                    f"Configured max_seq_length {self.config.max_seq_length} exceeds model maximum {native_max}"
                )
            try:
                model.max_seq_length = self.config.max_seq_length
            except (AttributeError, TypeError):
                pass
            self.max_seq_length = self.config.max_seq_length
        else:
            self.max_seq_length = int(native_max)
        self._cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0
        self._lock = RLock()
        self.stats = Counter()
        self.token_lengths: list[int] = []

    @staticmethod
    def _find_tokenizer(model):
        tokenizer = getattr(model, "tokenizer", None)
        if tokenizer is not None:
            return tokenizer
        try:
            first = model._first_module()
            return getattr(first, "tokenizer", None)
        except (AttributeError, IndexError, TypeError):
            return None

    @staticmethod
    def _find_max_length(model):
        value = getattr(model, "max_seq_length", None)
        if value is None:
            try:
                value = model.get_max_seq_length()
            except (AttributeError, TypeError):
                pass
        if value is None:
            first = None
            try:
                first = model._first_module()
            except (AttributeError, IndexError, TypeError):
                pass
            value = getattr(first, "max_seq_length", None)
        return int(value) if isinstance(value, (int, np.integer)) else None

    @property
    def model_name(self) -> str:
        return self.config.model_name

    def to(self, device: str):
        self.device = _resolve_device(device)
        self.model.to(self.device)
        return self

    def _prepared(self, text: str, role: str) -> str:
        return self.config.prefix_for(role) + text

    def _token_ids(self, text: str, *, add_special_tokens: bool) -> list[int]:
        if self.tokenizer is None:
            raise RuntimeError("The active encoder has no inspectable tokenizer")
        backend = self._measurement_backend
        if backend is not None:
            return list(backend.encode(text, add_special_tokens=add_special_tokens).ids)
        try:
            return list(self.tokenizer.encode(text, add_special_tokens=add_special_tokens))
        except TypeError:
            encoded = self.tokenizer(text, add_special_tokens=add_special_tokens)
            ids = encoded["input_ids"]
            return list(ids[0] if ids and isinstance(ids[0], list) else ids)

    def content_token_count(self, text: str) -> int:
        return len(self._token_ids(text, add_special_tokens=False))

    def input_token_count(self, text: str, role: str = "passage") -> int:
        return len(self._token_ids(self._prepared(text, role), add_special_tokens=True))

    def validate_inputs(self, texts: list[str], role: str) -> list[int]:
        lengths = [self.input_token_count(text, role) for text in texts]
        self.stats["input_checks"] += len(texts)
        self.stats["overflow_count"] += sum(length > self.max_seq_length for length in lengths)
        self.token_lengths.extend(lengths)
        overflows = [(index, length) for index, length in enumerate(lengths)
                     if length > self.max_seq_length]
        if overflows and self.config.overflow_policy == "error":
            details = ", ".join(f"#{index}={length}" for index, length in overflows[:8])
            suffix = " ..." if len(overflows) > 8 else ""
            raise EncoderOverflowError(
                f"{len(overflows)} {role} input(s) exceed {self.model_name} limit "
                f"{self.max_seq_length} (special tokens/prefix included): {details}{suffix}"
            )
        return lengths

    def split_overflow_text(self, text: str, role: str = "passage") -> list[tuple[str, int, int]]:
        """Split a long string into lossless tokenizer-offset slices within the window."""
        if self.input_token_count(text, role) <= self.max_seq_length:
            return [(text, 0, len(text))]
        if self.tokenizer is None:
            raise RuntimeError("Cannot split overflow without the active model tokenizer")
        try:
            backend = self._measurement_backend
            if backend is not None:
                offsets = backend.encode(text, add_special_tokens=False).offsets
            else:
                encoded = self.tokenizer(text, add_special_tokens=False,
                                         return_offsets_mapping=True)
                offsets = encoded["offset_mapping"]
                if offsets and isinstance(offsets[0], list):
                    offsets = offsets[0]
            offsets = [(int(start), int(end)) for start, end in offsets if int(end) > int(start)]
        except (TypeError, KeyError, NotImplementedError) as exc:
            raise RuntimeError(
                "Overflow split requires a fast tokenizer with character offset mappings"
            ) from exc
        if not offsets:
            raise RuntimeError("Tokenizer returned no character offsets for a nonempty overflow")

        empty_overhead = self.input_token_count("", role)
        token_window = max(1, self.max_seq_length - empty_overhead)
        pieces = []
        token_index = 0
        char_start = 0
        while token_index < len(offsets):
            token_end = min(len(offsets), token_index + token_window)
            char_end = offsets[token_end - 1][1]
            candidate = text[char_start:char_end]
            while (candidate and self.input_token_count(candidate, role) > self.max_seq_length
                   and token_end > token_index + 1):
                token_end -= 1
                char_end = offsets[token_end - 1][1]
                candidate = text[char_start:char_end]
            if not candidate or char_end <= char_start:
                raise RuntimeError("Tokenizer offset split failed to advance through the source text")
            if self.input_token_count(candidate, role) > self.max_seq_length:
                raise EncoderOverflowError(
                    "A single tokenizer unit plus the required prefix/special tokens exceeds the model window"
                )
            pieces.append((candidate, char_start, char_end))
            char_start = char_end
            token_index = token_end

        if char_start < len(text):
            tail = text[char_start:]
            if pieces and self.input_token_count(pieces[-1][0] + tail, role) <= self.max_seq_length:
                previous_text, previous_start, _ = pieces[-1]
                pieces[-1] = (previous_text + tail, previous_start, len(text))
            elif tail.strip():
                raise RuntimeError("Trailing source text could not fit in an overflow split window")
            else:
                previous_text, previous_start, _ = pieces[-1]
                pieces[-1] = (previous_text + tail, previous_start, len(text))
        return pieces

    def encode_texts(self, texts, *, role: str = "passage", normalize_embeddings: bool = False,
                     show_progress_bar: bool = False) -> np.ndarray:
        if isinstance(texts, str):
            values = [texts]
        else:
            values = list(texts)
        if any(not isinstance(text, str) for text in values):
            raise TypeError("Encoder inputs must be strings")
        if not values:
            return np.empty((0, 0), dtype=np.float32)
        lengths = self.validate_inputs(values, role)
        outputs: list[np.ndarray | None] = [None] * len(values)
        missing: OrderedDict[str, list[int]] = OrderedDict()
        with self._lock:
            for index, text in enumerate(values):
                key = (role, text)
                cached = self._cache.get(key)
                if cached is not None:
                    self._cache_hits += 1
                    self._cache.move_to_end(key)
                    outputs[index] = cached
                else:
                    self._cache_misses += 1
                    missing.setdefault(text, []).append(index)
        if missing:
            encoded_texts = []
            owner_ranges = {}
            for text, indices in missing.items():
                if (lengths[indices[0]] > self.max_seq_length
                        and self.config.overflow_policy in {"split", "pool"}):
                    pieces = self.split_overflow_text(text, role)
                    self.stats["overflow_split_count"] += 1
                    self.stats["overflow_split_segments"] += len(pieces)
                else:
                    pieces = [(text, 0, len(text))]
                start = len(encoded_texts)
                encoded_texts.extend(piece for piece, _left, _right in pieces)
                owner_ranges[text] = (start, len(encoded_texts))
            prepared = [self._prepared(text, role) for text in encoded_texts]
            if self.config.overflow_policy == "truncate" and any(
                lengths[indices[0]] > self.max_seq_length for text, indices in missing.items()
            ):
                self.stats["actual_truncation_count"] += sum(
                    lengths[indices[0]] > self.max_seq_length for text, indices in missing.items()
                )
            self.stats["encoded_inputs"] += len(prepared)
            self.stats[f"encoded_{role}_inputs"] += len(prepared)
            encoded = self.model.encode(
                prepared,
                batch_size=self.config.batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress_bar,
                normalize_embeddings=normalize_embeddings,
            )
            if hasattr(encoded, "detach"):
                encoded = encoded.detach().cpu().numpy()
            encoded = np.asarray(encoded)
            if encoded.ndim == 1:
                encoded = encoded.reshape(1, -1)
            if len(encoded) != len(encoded_texts):
                raise ValueError("Encoder output count does not match input count")
            for text, indices in missing.items():
                start, end = owner_ranges[text]
                if self.config.overflow_policy == "pool" and end - start > 1:
                    weights = [max(1, self.content_token_count(piece))
                               for piece in encoded_texts[start:end]]
                    vector = np.average(encoded[start:end], axis=0, weights=weights).astype(
                        encoded.dtype, copy=False
                    )
                else:
                    vector = encoded[start:end].mean(axis=0)
                with self._lock:
                    if self.config.cache_size:
                        self._cache[(role, text)] = vector
                        self._cache.move_to_end((role, text))
                        while len(self._cache) > self.config.cache_size:
                            self._cache.popitem(last=False)
                for index in missing[text]:
                    outputs[index] = vector
        vectors = np.stack(outputs)
        if normalize_embeddings:
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
        return vectors

    def encode(self, inputs, *, role: str = "similarity", convert_to_numpy: bool = True,
               convert_to_tensor: bool = False, normalize_embeddings: bool = False,
               show_progress_bar: bool = False, **_kwargs):
        singular = isinstance(inputs, str)
        texts = [inputs] if singular else list(inputs)
        vectors = self.encode_texts(texts, role=role,
                                    normalize_embeddings=normalize_embeddings,
                                    show_progress_bar=show_progress_bar)
        if convert_to_tensor:
            import torch
            result = torch.as_tensor(vectors, device=self.device)
            return result[0] if singular else result
        if convert_to_numpy:
            return vectors[0] if singular else vectors
        import torch
        result = [torch.as_tensor(vector, device=self.device) for vector in vectors]
        return result[0] if singular else result

    def encode_queries(self, texts, **kwargs) -> np.ndarray:
        return self.encode_texts(texts, role="query", **kwargs)

    def encode_documents(self, texts, **kwargs) -> np.ndarray:
        return self.encode_texts(texts, role="passage", **kwargs)

    def encode_similarities(self, texts, **kwargs) -> np.ndarray:
        return self.encode_texts(texts, role="similarity", **kwargs)

    def cache_clear(self):
        with self._lock:
            self._cache.clear()
            self._cache_hits = self._cache_misses = 0

    def cache_info(self):
        return _CacheInfo(self._cache_hits, self._cache_misses,
                          self.config.cache_size, len(self._cache))

    def provenance(self) -> dict:
        resolved_revision = self.config.revision
        try:
            first = self.model._first_module()
            auto_model = getattr(first, "auto_model", None)
            resolved_revision = (resolved_revision
                                 or getattr(getattr(auto_model, "config", None), "_commit_hash", None))
        except (AttributeError, TypeError):
            pass
        if resolved_revision is None and "/" in self.model_name:
            try:
                from huggingface_hub.constants import HF_HUB_CACHE
                repo_cache = Path(HF_HUB_CACHE) / f"models--{self.model_name.replace('/', '--')}"
                ref_name = "main"
                ref_path = repo_cache / "refs" / ref_name
                if ref_path.is_file():
                    resolved_revision = ref_path.read_text(encoding="utf-8").strip() or None
                if resolved_revision is None:
                    snapshots = repo_cache / "snapshots"
                    candidates = sorted((path.name for path in snapshots.iterdir() if path.is_dir())) \
                        if snapshots.is_dir() else []
                    resolved_revision = candidates[-1] if candidates else None
            except (OSError, ImportError):
                pass
        tokenizer_name = getattr(self.tokenizer, "name_or_path", None)
        if tokenizer_name is None:
            tokenizer_name = getattr(self.tokenizer, "init_kwargs", {}).get("name_or_path")
        return {
            **asdict(self.config),
            "revision": resolved_revision,
            "tokenizer": tokenizer_name or self.model_name,
            "device": self.device,
            "actual_max_seq_length": self.max_seq_length,
            "prefixes": {role: self.config.prefix_for(role)
                         for role in ("query", "passage", "similarity")},
            "runtime_statistics": self.statistics(),
        }

    def statistics(self) -> dict:
        lengths = self.token_lengths
        if lengths:
            ordered = sorted(lengths)
            p95 = ordered[min(len(ordered) - 1, int(np.ceil(.95 * len(ordered))) - 1)]
            mean = float(np.mean(ordered))
            median = float(np.median(ordered))
            maximum = max(ordered)
        else:
            mean = median = p95 = maximum = 0
        checks = self.stats["input_checks"]
        return {
            "mean_token_length": mean,
            "median_token_length": median,
            "p95_token_length": p95,
            "maximum_token_length": maximum,
            "overflow_count": self.stats["overflow_count"],
            "overflow_rate": self.stats["overflow_count"] / checks if checks else 0.0,
            "actual_truncation_count": self.stats["actual_truncation_count"],
            "overflow_split_count": self.stats["overflow_split_count"],
            "overflow_split_segments": self.stats["overflow_split_segments"],
            "encoded_inputs": self.stats["encoded_inputs"],
            "input_checks": checks,
            "by_role": {key.removeprefix("encoded_").removesuffix("_inputs"): value
                        for key, value in self.stats.items()
                        if key.startswith("encoded_") and key.endswith("_inputs")
                        and key != "encoded_inputs"},
            "cache": self.cache_info()._asdict(),
        }


_DEFAULT_ENCODER: SentenceEncoder | None = None
_DEFAULT_LOCK = RLock()


def get_default_encoder(config: EncoderConfig | None = None) -> SentenceEncoder:
    global _DEFAULT_ENCODER
    with _DEFAULT_LOCK:
        if _DEFAULT_ENCODER is None:
            _DEFAULT_ENCODER = SentenceEncoder(config or EncoderConfig())
        elif config is not None and _DEFAULT_ENCODER.config != config:
            _DEFAULT_ENCODER = SentenceEncoder(config)
        return _DEFAULT_ENCODER


def set_default_encoder(encoder: SentenceEncoder | None):
    global _DEFAULT_ENCODER
    with _DEFAULT_LOCK:
        _DEFAULT_ENCODER = encoder
