"""Install the optional Down arm only inside the disposable, pinned model copy."""

import hashlib
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROTATIONS = ("plain", "h64", "h128", "s128")


def replace_once(path, anchor, new):
    text = path.read_text()
    if text.count(anchor) != 1:
        raise ValueError(f"Unexpected {path.name} interface: {anchor!r}")
    path.write_text(text.replace(anchor, new))


def attach(dst, rotation):
    if rotation not in ROTATIONS:
        raise ValueError(rotation)
    for name in ("r4_runtime.py", "r4_kernels.py", "r4_weights.py"):
        shutil.copyfile(HERE / name, dst / name)

    # The worker initializes the read-only bank once, before timed engine.generate.
    bench = dst / "bench_vllm_graph_32k.py"
    replace_once(
        bench,
        "        pv_runtime.begin(arm)",
        f"""        pv_runtime.begin(arm)
        import r4_runtime
        r4_runtime.begin(self, {rotation!r})""",
    )
    key = '"pv_trial": __import__("pv_runtime").record(),'
    replace_once(
        bench, key, key + '\n            "r4_down": __import__("r4_runtime").finish(),'
    )

    # Insert immediately after the W8 Gate/Up GEMM. The one-row decode branch
    # has already returned. Preserve original W8 inference during graph capture.
    moe = dst / "t150_moe.py"
    marker = "    hidden, row_scales = swiglu_int8(gate_up)\n    down_offsets ="
    replace_once(
        moe,
        marker,
        """    import r4_runtime
    if r4_runtime.active():
        return r4_runtime.project(layer, gate_up, sizes, routes)
"""
        + marker,
    )
    plugin = dst / "vllm_t150_portable.py"
    marker = "topk_weight=topk_weights, scaling_factor=1.0,\n            )"
    replace_once(plugin, marker, marker + ".to(x.dtype)")
    launcher = dst / "run_t150_portable.sh"
    marker = '  --mount type=bind,src="$source_tree",dst=/work,readonly'
    replace_once(
        launcher,
        marker,
        '  --mount type=bind,src="$T150_DOWN_DIR",dst=/r4_weights,readonly '
        + chr(92)
        + "\n"
        + marker,
    )
    paths = [bench, moe, plugin, launcher, *dst.glob("r4_*.py")]
    for p in paths:
        if p.suffix == ".py":
            compile(p.read_bytes(), str(p), "exec")
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def audit_down(requests, rotation):
    for sample in requests["warmup"] + requests["samples"]:
        assert sorted(w["rank"] for w in sample["workers"]) == [0, 1]
        for worker in sample["workers"]:
            if rotation is None:
                assert "r4_down" not in worker
            else:
                assert worker["r4_down"] == dict(
                    rotation=rotation, calls=192, per_layer=[4] * 48
                )
