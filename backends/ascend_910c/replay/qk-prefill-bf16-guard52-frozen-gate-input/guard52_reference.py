"""Use the independent PyTorch arithmetic with the matching BF16 mass guard."""
import inspect

from reference_causal_pair import reference


def with_bf16_mass_limit(original):
    source = inspect.getsource(original)
    old = "math.exp(40.0)"
    assert source.count(old) == 1
    namespace = {}
    exec(compile(source.replace(old, "math.exp(52.0)"), "<PyTorch-mass-limit-52>", "exec"),
         original.__globals__, namespace)
    return namespace[original.__name__]


bounded_reference = with_bf16_mass_limit(reference)
