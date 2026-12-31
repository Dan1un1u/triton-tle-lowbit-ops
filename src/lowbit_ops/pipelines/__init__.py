"""Model pipeline boundaries. Reading a recipe never imports a device runtime."""

from dataclasses import dataclass


@dataclass(frozen=True)
class PrefillStep:
    layer_tokens: int
    attention_kv_lengths: tuple[int, ...]

    def routed_rows(self, top_k: int) -> int:
        """Logical expert rows before kernel-specific padding."""
        if type(top_k) is not int or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        return self.layer_tokens * top_k


def prefill_steps(tokens: int, layer_chunk: int, attention_chunk: int) -> tuple[PrefillStep, ...]:
    """One request, empty initial cache. Split at layer boundaries before slicing Q."""
    if any(type(n) is not int or n < 1 for n in (tokens, layer_chunk, attention_chunk)):
        raise ValueError("token and chunk sizes must be positive integers")
    steps = []
    for start in range(0, tokens, layer_chunk):
        end = min(tokens, start + layer_chunk)
        lengths = tuple(min(i + attention_chunk, end) for i in range(start, end, attention_chunk))
        steps.append(PrefillStep(end - start, lengths))
    return tuple(steps)
