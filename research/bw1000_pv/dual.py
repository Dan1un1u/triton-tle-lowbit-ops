"""Untimed paired production check of 1099 against the original 1017 library.

vLLM consumes the output of 1099. After every prefill launch, repeat fit, pack,
and Attention from the same Q codes and physical KV pages. The peer uses the
1017 library and original Triton source from a verified, separate checkout.
Never write prompts, activations or measured times from this diagnostic.
"""

import argparse
import json
from pathlib import Path

KEYS = (8192, 16384, 24576, 32768)
N = 8192 * 32 * 128
VAR, PEER = 1099, 1017
FIELDS = ("codes", "meta", "flags", "invalid", "waves")


def extension():
    import peer_stage
    import torch
    from pv_worker import EXPECTED
    from pv_worker import Audit as Parent

    from quant_attention.prefill_layout import complete_geometry

    class Pair(Parent):
        def install_dual(self):
            op = self._pv
            assert op.variant == VAR and not op.active and len(op.mixed) == 192
            peer = peer_stage.Native("/work/peer_1017.so")
            info = json.loads(Path("run.json").read_bytes())["peer"]["proof"]
            assert (peer.digest, peer.source) == (info["binary"], info["stage"])
            assert op.api.digest != peer.digest and op.api.lib._handle != peer.lib._handle
            # Only the FRONT entry is referenced by the imported peer module.
            assert peer_stage.FRONT[PEER] == 2048 and peer_stage.policy(PEER) == (4, 2, 128)
            assert peer_stage.exp_mode(PEER) == 2 and peer_stage.range_factor(PEER, 8192) == 1.25
            assert [peer_stage.shift_limits(PEER, n) for n in KEYS] == [(4, 190.5)] + [(64, 381.0)] * 3
            self._compared = []
            primary = op.attend

            def checked(q, k, v, table, lengths, offsets, **kwargs):
                pos = op.current
                call = len(self._compared)
                assert pos == EXPECTED[call] and len(op.hits) == call
                n, layer_id = pos
                assert op.mixed[pos] == 256 and n == kwargs["max_seq_len"]
                out = primary(q, k, v, table, lengths, offsets, **kwargs)
                assert out.shape == (8192, 32, 128) and out.dtype == torch.bfloat16
                m = peer_stage.fit(v, table, PEER, n)
                args = peer_stage.pack(q, k, v, table, lengths, n, 256, m, PEER)
                geo = complete_geometry(table, lengths, offsets, n, 8192, 64, k.codes.shape[0])
                ref = torch.empty_like(out)
                mark = peer.flags(out.device)
                peer.complete(geo, args, ref, mark, 256, PEER, k, v, table, lengths, offsets)
                assert m.numel() == op.meta[layer_id].numel() == 1032
                assert m.dtype == op.meta[layer_id].dtype == torch.float32
                assert m.data_ptr() != op.meta[layer_id].data_ptr() and out.data_ptr() != ref.data_ptr()
                # Compare storage bits including signed zero, not float equality.
                # Keep CUDA/HIP counters in order until the request has returned.
                self._compared.append(
                    (
                        torch.count_nonzero(out.view(torch.int16) != ref.view(torch.int16)),
                        torch.count_nonzero(m.view(torch.int32) != op.meta[layer_id].view(torch.int32)),
                        torch.count_nonzero(mark != op.buffer[call]),
                        torch.count_nonzero(~torch.isfinite(out)),
                        torch.count_nonzero(mark),
                    )
                )
                return out

            op.attend = checked
            return dict(library=peer.digest, stage=peer.source, front=peer_stage.FRONT[PEER])

        def collect_dual(self):
            assert len(self._compared) == 192
            values = (
                torch.stack([v for call in self._compared for v in call]).reshape(192, len(FIELDS)).tolist()
            )
            self._compared.clear()
            groups = []
            for i, n in enumerate(KEYS):
                rows = values[i * 48 : (i + 1) * 48]
                assert len(rows) == 48
                groups.append(
                    dict(
                        keys=n,
                        elements=48 * N,
                        layers=len(rows),
                        totals=[sum(y) for y in zip(*rows, strict=True)],
                        details=[[j, *t] for j, t in enumerate(rows) if any(t)],
                    )
                )
            return groups

    return Pair


if __name__ == "dual":
    Audit = extension()


def main():
    from bw1000_official_aiter_graph import publish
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

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shards", type=int, choices=range(6), nargs="+", default=list(range(6)))
    p.add_argument("--limit", type=int, default=0)
    a = p.parse_args()
    assert __debug__ and a.limit >= 0 and len(set(a.shards)) == len(a.shards)
    run = json.loads(Path("run.json").read_bytes())
    opts = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="dual.Audit",
    )
    engine = LLM(**opts)
    report = install(engine, True, True)
    report.update(rpc(engine, "arm_pv", VAR, list(KEYS), 256))
    peer = rpc(engine, "install_dual")
    assert int(run["peer"]["pci"][5:7], 16) == report["dispatch"]["pci_bus_id"]
    assert rpc(engine, "select_pv", True)
    params = sampler(True)
    cases, _ = read_inputs(a.shards, a.limit)
    report.update(
        arm="PV-1099-dual-1017",
        source=run["pinned"],
        probe=run["probe"],
        case_set=CASE_HASH,
        peer=run["peer"],
        peer_loaded=peer,
        fields=FIELDS,
        shards=a.shards,
        limit=a.limit,
        sampling=[params.temperature, params.min_tokens, params.max_tokens, params.ignore_eos],
    )
    path = Path("dual.json")
    publish(path, report)
    for idx in range(-1, len(cases)):
        shard, index, x = cases[idx] if idx >= 0 else (-1, -1, ("warmup", inputs()[0]))
        row, _ = natural_request(engine, params, x[1])
        audit = row["audit"]
        stat = audit["pv"]
        assert stat["calls"] == stat["fit_calls"] == 192 and stat["checked_heads"] == 768
        pairs = rpc(engine, "collect_dual")
        sample = dict(
            shard=shard,
            index=index,
            domain=x[0],
            input_hash=row["input_hash"],
            output_hash=row["output_hash"],
            shifts=stat["shifted_heads"],
            tiles=stat["shifted_tiles"],
            waves=stat["rescue_waves"],
            checked=stat["calls"],
            graph_replays=audit["graph_replays"],
            forced=audit["frozen_output_steps"],
            chunks=pairs,
        )
        report["samples" if idx >= 0 else "warmup"].append(sample)
        if idx < 3 or idx % 8 == 7 or idx == len(cases) - 1:
            publish(path, report)
        if any(any(c["totals"][:4]) for c in pairs):
            publish(path, report)
            raise RuntimeError("Peer disagreement or a nonfinite result. See dual.json before continuing.")
        print(
            "untimed",
            shard,
            index,
            [sum(c["totals"][j] for c in pairs) for j in range(len(FIELDS))],
            flush=True,
        )
    report["complete"] = True
    publish(path, report)


if __name__ == "__main__":
    main()
