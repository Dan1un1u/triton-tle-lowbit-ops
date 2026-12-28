"""Switch the two long Prefill chunks while leaving the captured Decode graph intact."""
from pathlib import Path

from mixed_stripe_grid import _mixed_launch


def configure_long_stripes(worker, mode):
    import compact_full
    from launch_sdnn import SdnnKernel
    from backends.kunlun_p800 import down_sram_runtime

    state = getattr(worker, "_p800_late_long_stripes", None)
    if mode == "read_down":
        return down_sram_runtime.stats()
    if mode == "read_history_sha256":
        import hashlib
        return {ctx: hashlib.sha256(state["kernels"][stem].blob).hexdigest()
                for ctx, stem in state["chosen"].items()}
    if mode == "read_history_binaries":
        return state["chosen"].copy()
    if mode == "read":
        return state["calls"].copy()
    if mode not in ("stock", "mixed", "k512", "k512_third_slot", "k512_compact_scale_overlap", "k512_sram_down", "k512_sram_down_wide_history"):
        raise ValueError(mode)
    if state is None:
        state = {"mode": "stock", "calls": {}, "kernels": {}, "chosen": {}}
        worker._p800_late_long_stripes = state
        original = compact_full._native_kernel

        def load_native(symbol, device):
            if state["mode"] == "stock" or symbol != "p800_compact_exp_preset":
                return original(symbol, device)
            tile = 512 if state["mode"].startswith("k512") else 384
            binaries = {
                "k512_third_slot": "p800_compact_k512_third_p_slot",
                "k512_compact_scale_overlap": "p800_compact_k512_compact_scale_overlap",
                "k512_sram_down": "p800_compact_k512_compact_scale_overlap",
                "k512_sram_down_wide_history": "p800_history_640_depth3",
            }

            def launch(*args, clusters, cores):
                context, first = args[18], args[14]
                assert context in (24576, 32768) and first in (0, 192, 384)
                if first >= 288:
                    return
                stem = binaries.get(state["mode"], f"p800_compact_k{tile}_mixed_stripes")
                if stem not in state["kernels"]:
                    binary = Path(__file__).with_name("long_variant") / f"{stem}.xpubin"
                    state["kernels"][stem] = SdnnKernel(stem, binary)
                assert state["chosen"].setdefault(context, stem) == stem
                actual = _mixed_launch(state["kernels"][stem], device, context, 224, tile)
                actual(*args, clusters=clusters, cores=cores)
                state["calls"][context] = state["calls"].get(context, 0) + 1
            return launch

        compact_full._native_kernel = load_native
    state["mode"] = mode
    compact_full.COMPACT_PREFILL_K_SCALE = mode in (
        "k512_compact_scale_overlap", "k512_sram_down", "k512_sram_down_wide_history",
    )
    down_sram_runtime.configure(mode in ("k512_sram_down", "k512_sram_down_wide_history"))
    compact_full.LONG_KEY_TILE_CONTEXTS = frozenset((24576, 32768)) if mode.startswith("k512") else frozenset()
    state["calls"].clear()
    state["chosen"].clear()
    return worker.rank
