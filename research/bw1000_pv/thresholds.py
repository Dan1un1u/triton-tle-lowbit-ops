"""Safety probe for a single change to late V saturation detection.

A timed, answer-free screen uses the three development prompts only. Then a
separate untimed replay compares PyTorch at explicitly selected live positions.
No prompt identity or layer ever enters the kernel's routing policy.
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

KEYS = (8192, 16384, 24576, 32768)
ARMS = (1099, *range(1111, 1125))


def extension():
    import torch
    from pv_worker import EXPECTED, pipeline
    from sensitive import Audit as Base
    from sensitive import compare

    class Probe(Base):
        def begin_thresholds(self, positions):
            op = self._pv
            self._threshold_restore = pipeline.shared.write_paged_kv, op.forward, op.attend
            assert op.variant in ARMS
            return self.install_sensitive(True, op.variant, {tuple(k) for k in positions})

        @torch.inference_mode()
        def finish_thresholds(self):
            assert self._pending is None and list(self._history) == EXPECTED
            op = self._pv
            pipeline.shared.write_paged_kv, op.forward, op.attend = self._threshold_restore
            del self._threshold_restore
            op.select(False)
            precision = torch.get_float32_matmul_precision()
            rows = []
            try:
                torch.set_float32_matmul_precision("highest")
                for (n, layer), (q, out, flags, marks) in self._checks.items():
                    pairs = [self._history[k, layer] for k in KEYS if k <= n]
                    raw = (q, *(torch.cat(t, dim=0) for t in zip(*pairs, strict=True)))
                    rows.append(dict(keys=n, layer=layer, **compare(raw, out, flags, marks, op.variant)))
            finally:
                torch.set_float32_matmul_precision(precision)
                self._history.clear()
                self._checks.clear()
            return rows

    return Probe


if __name__ == "thresholds":
    Audit = extension()


def main():
    from bw1000_official_aiter_graph import publish
    from pv_capture import extras
    from pv_common import (
        BASE,
        CASE_HASH,
        inputs,
        install,
        natural_request,
        read_inputs,
        rpc,
        sampler,
    )
    from vllm import LLM

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--heldout", action="store_true")
    parser.add_argument("--cases", nargs="+", required=True, metavar="SHARD:INDEX:TOTAL_KV:LAYER")
    parser.add_argument("--arms", nargs="+", type=int, choices=ARMS)
    a = parser.parse_args()
    assert __debug__
    selected = defaultdict(set)
    for case in a.cases:
        s, i, n, l = map(int, case.split(":"))
        assert s in range(6) and i in range(64) and n in KEYS and l in range(48)
        selected[s, i].add((n, l))
    assert sum(map(len, selected.values())) == len(a.cases)
    run = json.loads(Path("run.json").read_bytes())
    a.arms = a.arms or run["screen_arms"]
    assert a.arms[0] == 1099 and len(set(a.arms)) == len(a.arms) and set(a.arms) <= set(run["screen_arms"])
    test = run["tested"]
    proof = test["proof"]
    assert proof["sha256"] == hashlib.sha256(Path("proof.json").read_bytes()).hexdigest()
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="thresholds.Audit",
    )
    engine = LLM(**options)
    launch = install(engine, True, True)
    board = launch["dispatch"]["pci_bus_id"]
    assert board == int(test["pci"][5:7], 16)
    cases, _ = read_inputs(sorted({s for s, i in selected}), 0)
    params = sampler(True)
    result = dict(
        source=run["pinned"],
        image=test["image"],
        probe=run["probe"],
        board=board,
        case_set=CASE_HASH,
        binary=proof["binary"],
        stage=proof["stage"],
        op=proof["sha256"],
        graph=launch["graph_mode"],
        capture=[
            launch["capture"][k] for k in ("matrix_key_decode", "matrix_value_decode", "packed_k_decode")
        ],
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
        complete=False,
        arms=a.arms,
        timed=[],
        diagnostics=[],
    )
    path = Path("thresholds.json")
    publish(path, result)

    def observe(v, prompt, targets=()):
        meta = rpc(engine, "arm_pv", v, list(KEYS), 256)
        assert (
            meta["variant"] == v and meta["binary"] == proof["binary"] and meta["stage"] == proof["stage"]
        )
        assert all(meta["coverage"][str(n)] == {str(h): 256 for h in range(48)} for n in KEYS)
        if targets:
            assert rpc(engine, "begin_thresholds", targets)
        assert rpc(engine, "select_pv", True)
        rec, _ = natural_request(engine, params, prompt)
        a = rec["audit"]
        obs = a["pv"]
        assert not any(
            a["feature_dispatch"].get(k, 0) for k in ("wave_token_query", "wave_fragment_schedule")
        )
        assert (
            obs["variant"] == v and obs["calls"] == obs["fit_calls"] == 192 and obs["checked_heads"] == 768
        )
        assert obs["by_keys"] == dict.fromkeys(KEYS, 48)
        item = dict(
            variant=v,
            calls=obs["calls"],
            input_hash=rec["input_hash"],
            output_hash=rec["output_hash"],
            heads=[obs["shifted_heads"].get(n, 0) for n in KEYS],
            tiles=obs["shifted_tiles"],
            waves=obs["rescue_waves"],
            graphs=a["graph_replays"],
            forced=a["frozen_output_steps"],
        )
        if targets:
            (rows,) = engine.collective_rpc("finish_thresholds", timeout=900, args=())
            assert sorted((r["keys"], r["layer"]) for r in rows) == targets
            item["checked"] = rows
        else:
            assert rpc(engine, "select_pv", False) is False
            item.update({k: rec[k] for k in ("prefill_s", "decode_s", "wall_s")})
        return item

    if a.heldout:
        prompts = dict(base=inputs()[0], **extras())
        for v in a.arms:
            observe(v, prompts["base"])
        for name, prompt in prompts.items():
            for order in (a.arms, a.arms[::-1]):
                rows = [observe(v, prompt) for v in order]
                result["timed"].append(dict(prompt=name, results=rows))
                publish(path, result)
                print("timed", name, order, flush=True)
    for s, i, entry in cases:
        if (s, i) not in selected:
            continue
        targets = sorted(selected[s, i])
        rows = []
        for v in a.arms:
            row = observe(v, entry[1], targets)
            rows.append(row)
            print(
                "untimed",
                s,
                i,
                v,
                targets,
                [round(z["pv_only_l2"] * 100, 5) for z in row["checked"]],
                flush=True,
            )
        result["diagnostics"].append(dict(shard=s, index=i, results=rows))
        publish(path, result)
    result["complete"] = True
    publish(path, result)


if __name__ == "__main__":
    main()
