"""C8, PV8 and CANN on one die. Profile only after measuring graph latencies."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from statistics import median

import torch
import torch_npu  # noqa: F401 - register the Ascend device before loading the replay harness
from bench_c8_paged_int8_pv import (
    BASELINE,
    BASELINE_SHA,
    C8_PAGE,
    DIM,
    KV_HEADS,
    PINS,
    QUERY,
    PagedInt8PVLink,
    Replay,
    SharedNZPrefill,
    capture,
    compact_codes,
    graph_samples,
    profile_graph,
    quantize_channels,
    save,
    write_prefill,
)
from bench_c8_paged_int8_pv import CONTEXT as CAPACITY

from contract import center_reference, score_reference, split_codes

ROOT = Path("/variant")
CFG = json.loads((ROOT / "sweep.json").read_text())


MID = CFG["mid"]
WIDE = CFG["wide"]
F16_SHA = "efb43bf981c9331a3416bc588b3d02e092245e9adf778327cb57303fa87afa51"
CONTEXT = 16384 if MID else CAPACITY
if MID:
    BASELINE = "f16"
    BASELINE_SHA = "efb43bf981c9331a3416bc588b3d02e092245e9adf778327cb57303fa87afa51"


def err(y, ref):
    y, ref = y.float(), ref.float()
    delta = y - ref
    row = delta.norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-30)
    return {
        "l2": float(
            (
                delta.square().sum(dtype=torch.float64)
                / ref.square().sum(dtype=torch.float64)
            ).sqrt()
        ),
        "row_p99": float(row.quantile(0.99)),
        "row_max": float(row.max()),
    }


def guard_rows(q, codes, scales, kc):
    """Place repeated copies of one real query around the overflow guard.

    Adapt the temperature to its visible prefix per 64-query tile. The
    other heads retain the real queries. Stress cases never enter timing.
    """
    dot = kc[:CONTEXT, 0].float() @ codes.reshape(-1, 16, 128)[0, 3].float()
    logits = score_reference(dot, scales.reshape(-1, 16)[0, 3], WIDE)
    assert logits[: CONTEXT - QUERY].max() > 0
    x = logits[None, :].expand(128, -1)
    end = (CONTEXT - QUERY + 64 * (torch.arange(128) + 1))[:, None]
    x = x.masked_fill(torch.arange(CONTEXT)[None, :] >= end, -torch.inf)
    target = torch.tensor([50.0, 51.0, 51.5, 51.8, 52.2, 52.5, 53.0, 54.0]).repeat(16)
    low = torch.zeros_like(target)
    high = 55.0 / x.amax(1)
    for _ in range(13):
        mid = (low + high) * 0.5
        gt = (x * mid[:, None]).logsumexp(1) > target
        low, high = torch.where(gt, low, mid), torch.where(gt, mid, high)
    base = q[0, 3].cpu().float()
    return (base[None, :] * mid.repeat_interleave(64)[:, None]).to(q)


def run(rank, out, report, bins):
    replay = Replay(Path("/real-fixtures"), rank, out.parent)
    assert replay.sha == PINS[rank]
    q, k, v = replay.q, replay.k, replay.v
    digest = replay.sha
    if MID:
        path = Path(f"/mid-fixtures/rank{rank}-layer2-kv16384.pt")
        digest = sha256(path.read_bytes()).hexdigest()
        assert (
            digest
            == (
                "4e059e048b93cc7a8087f873546b4e1c1c5380e432306b294b9e2c33a06ffc59",
                "7e1d889ef17e5241ccc2f55656b82174acb02d38324095eed4bbd3d1cc7a07a6",
            )[rank]
        )
        mid = torch.load(path, weights_only=True, map_location="cpu")
        q, k, v = (mid[t].contiguous().to(q.device) for t in ("query", "key", "value"))
        assert k.shape == v.shape == (CONTEXT, 2, 128)
        # C8 descriptor has a fixed 32K capacity. Only 16K entries are visible.
        k, v = (torch.cat([x, torch.zeros_like(x)]) for x in (k, v))
    record = {"sha256": digest, "stats": {}}
    report["ranks"][str(rank)] = record
    shared = SharedNZPrefill(
        replay.module, q.device, out.parent / f"test-rank{rank}", bins
    )
    kc, sk = quantize_channels(k)
    vc, sv = quantize_channels(v)
    scales = sk.to(q.device), sv.to(q.device)
    shape = (CAPACITY // C8_PAGE + 1, KV_HEADS, DIM // 32, C8_PAGE, 32)
    cache = tuple(
        torch.empty(shape, device=q.device, dtype=torch.int8) for _ in range(2)
    )
    write_prefill((k, v), scales, cache, 64)
    assert compact_codes(cache[0]).equal(kc) and compact_codes(cache[1]).equal(vc)
    shared.prepare_value(cache[1], scales[1], context=CONTEXT)
    shared.prepare_query(q, scales[0], BASELINE, native_q=True)
    begin = CONTEXT - QUERY
    outputs = {}
    captured = {}
    verified = {}
    centers = {}

    def complete(name, target):
        write_prefill(
            (k[begin:CONTEXT], v[begin:CONTEXT]), scales, cache, 64, begin=begin
        )
        if name not in CFG["names"]:
            shared.prepare_value(cache[1], scales[1], context=CONTEXT, begin=begin)
        if name in centers:
            centers[name].prepare(CONTEXT)
            centers[name].write(begin, CONTEXT)
        return shared.run(q, cache, scales, CONTEXT, target, name, native_q=True)

    for name in bins:
        if name in CFG["names"]:
            from center_runtime import Center

            assert name == "pv8"
            c = centers[name] = Center(cache[1], scales[1], CONTEXT)
            refc = center_reference(vc, CONTEXT)
            expected, ratio = split_codes(vc, refc)
            actual_center = c.center.cpu().float()
            assert actual_center.equal(refc), (
                "center",
                (actual_center != refc).sum().item(),
            )
            actual_codes = compact_codes(c.storage[:65])
            assert c.words[0::2].cpu().view(torch.float32).equal(ratio.flatten() / 512)
            assert (c.words[1::2].cpu() == 0).all()
            assert c.full_bias.cpu().equal(
                vc.view(64, 512, 256).int().sum(1).view(-1) * 128
            )
            restored = (vc.float() * sv.float()).bfloat16()
            assert (
                c.packed[:, 256:]
                .cpu()
                .equal(restored[:2].transpose(0, 1).reshape(2, -1))
            )
            assert actual_codes.equal(expected), (
                "work codes",
                (actual_codes != expected).sum().item(),
                (actual_codes.int() - expected.int()).abs().max().item(),
            )
            assert c.bias_out.cpu().equal(
                expected.view(64, 512, 256).int().sum(1).view(-1) * 128
            )
            shared.links[name] = PagedInt8PVLink(
                shared.links[name], c.storage, scales[1]
            )
            c.bind(shared.links[name], wide=WIDE)
        outputs[name] = torch.empty_like(q)
        print("RUN", rank, name, flush=True)
        shared.attend(cache, scales, CONTEXT, outputs[name], name, observe=True)
        flags = shared.reject_flags.cpu().bool()
        verified[name] = outputs[name].cpu()
        assert verified[name].isfinite().all(), name
        record["stats"][name] = {
            "rejects": int((~flags.all(1)).sum()),
            **err(verified[name], verified[BASELINE]),
        }
        captured[name] = capture(lambda name=name: complete(name, outputs[name]))
    if CFG.get("vendor"):
        from bench_c8_probability_order import full_context_cann_calls

        cann_ready, cann_update = full_context_cann_calls(replay)
        captured["cann"] = capture(cann_update)
    times = graph_samples(captured, CFG["rounds"])
    if CFG.get("ready"):
        inputs_ready = {
            name: capture(
                lambda name=name: shared.attend(
                    cache, scales, CONTEXT, outputs[name], name
                )
            )
            for name in bins
        }
        if CFG.get("vendor"):
            inputs_ready["cann"] = capture(cann_ready)
        record["ready"] = graph_samples(inputs_ready, CFG["rounds"])
    record["times"] = times
    for name in bins:
        stats = record["stats"][name]
        stats.update(
            ms=median(times[name]),
            vs_c8=median(times[BASELINE]) / median(times[name]),
            wins=sum(x < y for x, y in zip(times[name], times[BASELINE])),
            repeat=outputs[name].cpu().equal(verified[name]),
        )
        print("BENCH", rank, name, json.dumps(stats)[:600], flush=True)
        if not stats["repeat"]:
            print(
                "MISMATCH", name, err(outputs[name].cpu(), verified[name]), flush=True
            )
            stats["bad_rows"] = int(
                (outputs[name].cpu() != verified[name]).any(-1).sum()
            )
    if CFG.get("future_check"):
        perturb_suffix(record, rank, v, sv, centers, verified, captured, outputs, begin)
    if CFG.get("export"):
        for n in bins:
            if n in CFG["names"]:
                assert n in centers
        codes = shared.query.codes.cpu()
        scale = shared.query.scales.cpu()
        args = {
            "rank": rank,
            "wide": WIDE,
            "q": q.cpu(),
            "k": k[:CONTEXT].cpu(),
            "v": v[:CONTEXT].cpu(),
            "qc": codes,
            "qs": scale,
            "kc": kc[:CONTEXT],
            "vc": vc[:CONTEXT],
            "sk": sk,
            "sv": sv,
            "centers": {n: c.center.cpu() for n, c in centers.items()},
            "outputs": verified,
        }
        torch.save(args, out.parent / f"proof{rank}.pt")
        for case in (
            ["normal", "stress", "boundary"]
            if CFG.get("guard_test")
            else ["normal", "stress"]
        ):
            probe = q.clone()
            if case == "stress":
                probe[:, 3].mul_(32)
            if case == "boundary":
                probe[:, 3].copy_(guard_rows(q, codes, scale, kc))
            details = record[case] = {}
            flagged = None
            for name in bins:
                buf = outputs[name]
                shared.run(
                    probe,
                    cache,
                    scales,
                    CONTEXT,
                    buf,
                    name,
                    native_q=True,
                    observe=True,
                )
                flags = shared.reject_flags.cpu().bool()
                fail = ~flags.all(1)
                rows = (
                    fail.view(8, 128).T.repeat_interleave(64, 0).repeat_interleave(2, 1)
                )
                result = buf.cpu()
                assert torch.isfinite(result).all()
                if name in ("s8", "f16"):
                    flagged = flags
                    baseline = result
                details[name] = {
                    "reference": ("f16" if WIDE else "s8") if name == "pv8" else name,
                    "rejects": int(fail.sum()),
                    "flag_diff": int((flags != flagged).sum()),
                    "rejection_exact": bool(result[rows].equal(baseline[rows])),
                    "error": err(result, baseline),
                }
                if case == "normal":
                    assert result.equal(verified[name])
                print("CHECK", rank, name, case, details[name], flush=True)
        shared.prepare_query(q, scales[0], BASELINE, native_q=True)
    save(out, report)
    if rank == 0:
        record["profiles"] = {}
        for name in CFG["profile"]:

            def direct(name=name):
                return shared.attend(cache, scales, CONTEXT, outputs[name], name)

            item = record["profiles"][name] = {}
            for key, fn, metric in [
                ("direct", direct, "PipeUtilization"),
                ("graph", captured[name], "MemoryAccess"),
            ]:
                (row,) = profile_graph(fn, out.parent / "profiles" / name / key, metric)
                row["all_durations_us"] = {
                    k: v["median_counters"].get("Duration(us)")
                    for k, v in row["kernels"].items()
                }
                row["kernels"] = {
                    k: v
                    for k, v in row["kernels"].items()
                    if "token_prefill_carried" in k
                }
                assert row["kernels"]
                item[key] = row
                save(out, report)


def perturb_suffix(record, rank, v, sv, centers, verified, captured, outputs, begin):

    # Separate post-timing check. V's static calibration scale is held
    # fixed. Both the original slot writes and PV work codes are re-run.
    assert centers["pv8"].words.numel() == 32768
    baseline = verified["pv8"]
    original = v.clone()

    def current():
        captured["pv8"]()
        return outputs["pv8"].cpu()

    assert current().equal(baseline)
    factors = centers["pv8"].words.cpu().view(64, 2, 128, 2)
    checks = record["future"] = []
    for cut in (
        1,
        3,
        4,
        63,
        64,
        65,
        255,
        508,
        511,
        512,
        513,
        1023,
        2043,
        4096,
        4341,
        8187,
        8191,
    ):
        # Query cut-1 can see exactly keys [0, begin+cut) and nothing else.
        first = begin + cut
        v.copy_(original)
        # Force formerly in-range values out of range in the unavailable suffix.
        sign = torch.where(centers["pv8"].center.cpu().float() > 0, -1.0, 1.0)
        flip = (sv.cpu().float() * sign * 127.75).bfloat16().to(v.device)
        v[first:CONTEXT].copy_(flip[None].expand(CONTEXT - first, -1, -1))
        y = current()
        assert torch.isfinite(y).all()
        metadata = centers["pv8"].words.cpu().view(64, 2, 128, 2)
        block = first // 512
        assert metadata[:block].equal(factors[:block])
        before = int(torch.count_nonzero(baseline[:cut] != y[:cut]))
        after = int(torch.count_nonzero(baseline[cut:] != y[cut:]))
        changed = int(
            torch.count_nonzero(metadata[block, :, :, 0] != factors[block, :, :, 0])
        )
        check = {
            "cut": cut,
            "checked": baseline[:cut].numel(),
            "visible_changes": before,
            "later_changes": after,
            "changed_scales": changed,
        }
        print("FUTURE", rank, check, flush=True)
        checks.append(check)
        assert before == 0 and after > 0
    assert sum(r["changed_scales"] > 0 and r["cut"] % 512 != 0 for r in checks) >= 10
    v.copy_(original)
    assert current().equal(baseline)
    assert factors.equal(centers["pv8"].words.cpu().view(64, 2, 128, 2))
    record["recovered"] = True


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(3)
    assert torch.npu.device_count() == 1
    bins = {BASELINE: Path(f"/shared-scalar/shared-{BASELINE}.o")}
    if WIDE:
        bins["f16"] = Path("/shared-scalar/shared-f16.o")
        assert sha256(bins["f16"].read_bytes()).hexdigest() == F16_SHA
    bins.update({n: ROOT / (n + ".o") for n in CFG["names"]})
    shas = {name: sha256(path.read_bytes()).hexdigest() for name, path in bins.items()}
    assert shas[BASELINE] == BASELINE_SHA
    assert not any(shas[BASELINE] == shas[n] for n in CFG["names"])
    report = {"completed": False, "sha256": shas, "config": CFG, "ranks": {}}
    for rank in CFG["ranks"]:
        run(rank, out, report, bins)
    report["completed"] = all(
        d["repeat"] for row in report["ranks"].values() for d in row["stats"].values()
    )
    save(out, report)
    print("DONE")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
