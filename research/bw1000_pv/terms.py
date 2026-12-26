"""Untimed replay to distinguish V clipping, V rounding, P127 and edge errors.

Uses the verified 1099 variant on an entire 32K prompt. Attribution operates
on real BF16 Q/K/V after generation. It cannot influence the model or scores.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from grid import KEYS, ORDER, VAR, budget


def parse_case(text):
    shard, idx, keys, layer = map(int, text.split(":"))
    if not (0 <= shard < 6 and 0 <= idx < 64 and keys in KEYS and 0 <= layer < 48):
        raise ValueError("Use shard:index:total_KV:layer, zero-based")
    return shard, idx, keys, layer


def extension():
    import torch
    from front_error import decompose
    from sensitive import Audit as Base
    from sensitive import compare

    class Check(Base):
        @torch.inference_mode()
        def attribute(self, selected):
            assert self._pv.variant == VAR and self._every_output and self._pending is None
            assert list(self._checks) == list(self._history) == ORDER
            precision = torch.get_float32_matmul_precision()
            rows = []
            try:
                torch.set_float32_matmul_precision("highest")
                for n, layer in selected:
                    q, out, flags, marks = self._checks[n, layer]
                    assert q.device.type == out.device.type == "cpu"
                    assert not bool(flags.any()), "Use the separate repair oracle on rescued rows"
                    pairs = [self._history[b, layer] for b in KEYS if b <= n]
                    raw = (q.to(flags.device), *(torch.cat(t, dim=0) for t in zip(*pairs, strict=True)))
                    check = compare(raw, out.to(flags.device), flags, marks, VAR)
                    args = (2048, 1.25, 4) if n == 8192 else (0, 1.0, 64)
                    item = decompose(layer, *args, raw=raw)
                    guard = item["earliest"][str(args[2])]
                    assert guard == [m if m < n else None for m in marks]
                    item["verification"] = check
                    # The additive decomposition uses FP32 BMM on deltas. The
                    # independent reference orders its accumulation by tile.
                    gap = abs(check["pv_only_l2"] - item["incremental_l2"]["all"])
                    assert gap < 1.0e-5, (n, layer, gap)
                    rows.append(item)
            finally:
                torch.set_float32_matmul_precision(precision)
                self._checks.clear()
                self._history.clear()
            return rows

    return Check


if __name__ == "terms":
    Audit = extension()


def main():
    from bw1000_official_aiter_graph import publish
    from pv_common import (
        BASE,
        CASE_HASH,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from vllm import LLM

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases", nargs="+", required=True, type=parse_case)
    a = p.parse_args()
    assert __debug__ and len(set(a.cases)) == len(a.cases)
    selected = defaultdict(list)
    for s, i, n, layer in a.cases:
        selected[s, i].append((n, layer))
    budget()
    run = json.loads(Path("run.json").read_bytes())
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="terms.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, True)
    report.update(rpc(engine, "arm_pv", VAR, list(KEYS), 256))
    assert report["binary"] == run["tested"]["proof"]["binary"]
    assert report["stage"] == run["tested"]["proof"]["stage"]
    assert report["dispatch"]["pci_bus_id"] == int(run["tested"]["pci"][5:7], 16)
    assert rpc(engine, "install_sensitive", True) and rpc(engine, "watch_every_output")
    assert rpc(engine, "select_pv", True)
    params = sampler(True)
    report.update(
        arm="1099_error_terms",
        case_set=CASE_HASH,
        probe=run["probe"],
        source=run["pinned"],
        tested=run["tested"],
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
    )
    dest = Path("terms.json")
    publish(dest, report)
    for (s, i), positions in sorted(selected.items()):
        budget()
        cases, _ = read_inputs([s], 0)
        shard, index, example = cases[i]
        assert (shard, index) == (s, i)
        rec, _ = natural_request(engine, params, example[1])
        obs = rec["audit"]["pv"]
        assert obs["calls"] == obs["fit_calls"] == 192 and obs["variant"] == VAR
        assert obs["checked_heads"] == 768 and {
            int(n): v for n, v in obs["by_keys"].items()
        } == dict.fromkeys(KEYS, 48)
        (rows,) = engine.collective_rpc("attribute", timeout=900, args=(positions,))
        assert [(r["keys"], r["layer"]) for r in rows] == positions
        report["samples"].append(
            dict(
                shard=s,
                index=i,
                domain=example[0],
                input_hash=rec["input_hash"],
                output_hash=rec["output_hash"],
                calls=obs["calls"],
                graphs=rec["audit"]["graph_replays"],
                forced=rec["audit"]["frozen_output_steps"],
                checked=rows,
            )
        )
        publish(dest, report)
        print("Attributed complete tensors", s, i, positions, flush=True)
    report["complete"] = True
    publish(dest, report)


if __name__ == "__main__":
    main()
