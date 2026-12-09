"""Locate native MUSA artifacts restored from the pinned S5000 handoff."""
import os
from pathlib import Path


def library_path(filename):
    directory = os.environ.get("LOWBIT_S5000_NATIVE_DIR")
    handoff = os.environ.get("LOWBIT_S5000_HANDOFF")
    if directory:
        path = Path(directory) / filename
    elif handoff:
        parent = "qwen3_int8" if filename == "s5000-prefill-vector.so" else "backends/mthreads_s5000"
        path = Path(handoff) / parent / filename
    else:
        path = Path(__file__).with_name(filename)
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; see the S5000 backend README for the pinned native assets")
    return path
