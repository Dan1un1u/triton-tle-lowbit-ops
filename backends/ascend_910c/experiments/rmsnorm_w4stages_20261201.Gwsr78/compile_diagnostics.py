"""Read compiler metadata and static operations from a launched Triton kernel."""

import hashlib
import re
from collections import Counter
from collections.abc import Mapping
from pathlib import Path


_METADATA_FIELDS = (
    "arch", "kernel_name", "hash", "mix_mode", "parallel_mode", "compile_mode",
    "workspace_size", "required_ub_bits", "shared_mem_dynamic_size", "bs_task_type",
    "num_stages", "multibuffer", "enable_dynamic_cv_pipeline", "auto_blockify_size",
)
_OP = re.compile(
    r'^\s*(?:(?:%[^=\n]+)\s*=\s*)?"?([A-Za-z][A-Za-z\d_]*(?:\.[A-Za-z][A-Za-z\d_]*)+)"?(?=[\s(])',
    flags=re.MULTILINE,
)
_POINTER_LOAD_TYPE = re.compile(r"tensor<([1-9][0-9]*x(?:[1-9][0-9]*x)*)!tt\.ptr<([!\w]+)(?:,\s*\d+)?>")
_TEXT_IR_STAGES = {"ttir", "ttgir", "ttadapter", "bcmlir", "hivmir", "mlir", "llir"}


def _get_field(metadata, name):
    return metadata.get(name) if isinstance(metadata, Mapping) else getattr(metadata, name, None)


def _operations(ir):
    return Counter(match.group(1) for match in _OP.finditer(ir))


def _load_types(ir):
    types = Counter()
    for line in ir.splitlines():
        op = _OP.match(line)
        if op is None or op.group(1) != "tt.load":
            continue
        descriptor = _POINTER_LOAD_TYPE.search(line)
        if descriptor is not None:
            shape, element = descriptor.groups()
            types[f"{shape}{element}"] += 1
    return dict(sorted(types.items()))


def _summarize_stage(stage, ir):
    counts = _operations(ir)
    groups = {
        "loads": ("load", "maskedload", "masked_load", "vload"),
        "stores": ("store", "maskedstore", "masked_store", "vstore"),
        "bitwise": ("andi", "ori", "xori", "shrui", "shrsi", "shli", "and", "or", "xor", "lshr", "ashr", "shl"),
        "casts": ("extsi", "extui", "trunci", "trunc", "sext", "zext", "bitcast"),
        "layout": ("join", "interleave", "transpose", "trans", "shuffle", "deinterleave", "shufflevector"),
        "dot": ("dot", "matmul", "batch_matmul", "mmad", "mad"),
        "copies": ("copy", "tensor_load", "tensor_store", "dma"),
    }
    result = {
        "group_counts": {
            group: sum(count for op, count in counts.items() if op.rsplit(".", 1)[-1] in endings)
            for group, endings in groups.items()
        },
        "operation_counts": dict(sorted(counts.items())),
        "sha256": hashlib.sha256(ir.encode("utf-8")).hexdigest(),
    }
    if stage in ("ttir", "ttgir"):
        result["pointer_load_shapes_by_element_type"] = _load_types(ir)
    return result


def describe(compiled, *, output_dir=None):
    """Summarize a CompiledKernel and optionally save its textual IR stages.

    Static IR counts include address operations and do not multiply loop bodies.
    The workspace field is the compiler's per-launch-block allocation metadata.
    A missing workspace field is represented as null for auditability.
    """
    if compiled is None:
        return {"available": False, "reason": "launch did not return a CompiledKernel"}
    metadata = getattr(compiled, "metadata", None)
    asm = getattr(compiled, "asm", {})
    info = {
        "available": metadata is not None,
        "compiler_metadata": {
            name: value for name in _METADATA_FIELDS
            if (value := _get_field(metadata, name)) is not None
        },
        "gm_workspace_bytes_per_launch_block": _get_field(metadata, "workspace_size"),
        "required_ub_bits": _get_field(metadata, "required_ub_bits") or None,
        "ir_counts_scope": "static IR operations, including address operations; loop counts and hardware instructions are separate",
        "ir": {},
        "binary": {},
    }
    for stage, code in asm.items():
        if isinstance(code, bytes) and stage in {"npubin", "cubin", "hsaco"}:
            info["binary"][stage] = {"size": len(code), "sha256": hashlib.sha256(code).hexdigest()}
        if stage not in _TEXT_IR_STAGES or not isinstance(code, str):
            continue
        info["ir"][stage] = _summarize_stage(stage, code)
        if output_dir is not None:
            directory = Path(output_dir)
            directory.mkdir(parents=True, exist_ok=True)
            (directory / f"kernel.{stage}").write_text(code, encoding="utf-8")
    return info
