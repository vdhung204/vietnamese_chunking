"""Read full token sequences without changing the model tokenizer's state."""

from copy import deepcopy


def untruncated_backend(tokenizer):
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is None:
        return None
    measurement = deepcopy(backend)
    measurement.no_truncation()
    measurement.no_padding()
    return measurement
