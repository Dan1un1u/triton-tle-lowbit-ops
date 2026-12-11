"""GPU dispatch targets for RMSNorm."""
from .shared import _rmsnorm, _rmsnorm_heads

__all__ = ["_rmsnorm", "_rmsnorm_heads"]
