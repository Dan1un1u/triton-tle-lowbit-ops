"""Measure the complete 32K paged INT8 PV contract and BF16 fallback."""

from hashlib import sha256
import math
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu

from bench_c8_probability_order import ROUNDS, full_context_cann_calls, save
from bench_paired_fixpipe import BASELINE, BASELINE_SHA, savings_between
from bench_shared_joint_kv import compact_codes, quantize_channels, reference_arguments
from bench_shared_main_k import PINS, pytorch_reference
from c8_paged_int8_pv_runtime import BAND, DIAGNOSTIC_BYTES, MODE, SCORE_BYTES, SITES, WORKSPACE_BYTES, PagedInt8PVLink
from c8_prefill_source import write_prefill
from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, HEADS, KV_HEADS, QUERY, SharedNZPrefill
from profile_shared_attention_core import profile_graph
from replay_fallback import Replay, capture, graph_samples
from replay_guard import error


QUERY_TILES = (0, 960, 1024, 4096, 8128)
ROWS = 64


def pytorch_int8_pv(q, kc, vc, value_scale, fallback):
    q_codes, q_scales = q.codes.cpu(), q.scales.cpu()
    results, flags = [], []
    band_keys = torch.arange(BAND, dtype=torch.int64)
    for first in QUERY_TILES:
        positions = first + torch.arange(ROWS, dtype=torch.int64)
        tokens = positions.repeat_interleave(2)
        band_count = (CONTEXT - QUERY + first + ROWS + BAND - 1) // BAND
        phase = ((((tokens[:, None] * 19 + band_keys[None, :] * 151) & 255).float() + .5) / 256 - .5)
        tile_result = torch.empty((ROWS, HEADS, DIM), dtype=torch.bfloat16)
        tile_flags = []
        for head in range(0, HEADS, 2):
            kvhead = head // (HEADS // KV_HEADS)
            queries = q_codes[positions, head:head + 2].reshape(-1, DIM).float()
            coeff = (q_scales[positions, head:head + 2].reshape(-1, 1) * (1024 / math.sqrt(DIM))).half()
            mass = torch.zeros((2 * ROWS, 1), dtype=torch.float32)
            num = torch.zeros((2 * ROWS, DIM), dtype=torch.float32)
            for band in range(band_count):
                offset = band * BAND
                select = slice(offset, offset + BAND)
                keys = kc[select, kvhead].float()
                values = vc[select, kvhead].float()
                scores = (queries @ keys.T / 1024).round().clamp(-128, 127)
                scaled = (scores.half() * coeff).float()
                visible = offset + band_keys[None, :] <= CONTEXT - QUERY + tokens[:, None]
                weights = scaled.masked_fill(~visible, -float("inf")).exp()
                mass += weights.sum(-1, keepdim=True)
                peak = weights.amax(-1, keepdim=True).clamp_min(1e-20)
                quantized = (weights * (127 / peak) + phase).clamp_max(127).half().round().float()
                partial = (quantized @ values / BAND).half().float()
                num += partial * (peak * (BAND / 127.0))
            valid = (mass >= math.exp(-40)) & (mass <= math.exp(52))
            tile_flags.append(valid.view(2, ROWS).all(dim=1))
            if valid.all():
                out = (num * value_scale[kvhead].float() / mass).bfloat16()
                tile_result[:, head:head + 2] = out.view(ROWS, 2, DIM)
            else:
                tile_result[:, head:head + 2] = fallback[first:first + ROWS, head:head + 2]
        results.append(tile_result)
        flags.append(torch.stack(tile_flags))
    return torch.cat(results), torch.stack(flags)


def check_last_handoff(shared, kc, vc):
    # The last scheduled task on site 0 is query tile 3, head pair 4.
    site, last_task = 0, (1023 // SITES) * SITES
    kvhead, relative = divmod(last_task, 512)
    tile, pair = divmod(relative, 4)
    tile = 127 - tile
    head = 2 * (4 * kvhead + pair)
    first = tile * ROWS
    end = CONTEXT - QUERY + first + ROWS
    band, live = divmod(end - 1, BAND)
    live += 1
    key_start = band * BAND
    slot = WORKSPACE_BYTES // (2 * SITES)
    begin = (2 * site + band % 2) * slot
    link = shared.links[MODE]
    state = link.workspace[begin:begin + slot].cpu()
    raw = state[:SCORE_BYTES].view(2 * ROWS, BAND)
    prob = state[SCORE_BYTES:2 * SCORE_BYTES].view(2 * ROWS, BAND)
    product = state[2 * SCORE_BYTES:].view(torch.float16).view(2 * ROWS, DIM)
    q8 = shared.query.codes[first:first + ROWS, head:head + 2].cpu().reshape(-1, DIM).float()
    want_score = (q8 @ kc[key_start:key_start + live, kvhead].float().T / BAND).round().clamp(-128, 127)
    want_product = (prob[:, :live].float() @ vc[key_start:key_start + live, kvhead].float() / BAND).half()
    scales = shared.handoff_scale[first:first + ROWS, head:head + 2].cpu().reshape(-1, 1)
    coeff = (scales * (128 / math.sqrt(DIM))).half()
    positions = (first + torch.arange(ROWS)).repeat_interleave(2)[:, None]
    visible = torch.arange(end)[None, :] <= CONTEXT - QUERY + positions
    full_score = (q8 @ kc[:end, kvhead].float().T / BAND).round().clamp(-128, 127)
    weights = (full_score.half() * coeff).float().masked_fill(~visible, -float("inf")).exp()
    weight = weights[:, key_start:]
    peak = weight.amax(-1, keepdim=True).clamp_min(1e-20)
    phase = ((((positions * 19 + torch.arange(live) * 151) & 255).float() + .5) / 256 - .5)
    want_p = (weight * (127 / peak) + phase).clamp_max(127).half().round()
    want_mass = weights.sum(-1)
    diag_end = WORKSPACE_BYTES + DIAGNOSTIC_BYTES
    diag = link.workspace[WORKSPACE_BYTES:diag_end].cpu().view(torch.float32)
    mass = diag[:2 * ROWS * 8].view(2 * ROWS, 8)[:, 0]
    vector = diag[2 * ROWS * 8:].view(2, 4, 8)
    coefficients = vector[:, 3, :].contiguous().view(torch.float16).float()
    flags = link.raw_flags.view(torch.int32).reshape(-1, 2, 16)
    guard = flags[head // 2 * 128 + tile].cpu()[:, [0, 1, 8, 9]]
    result = dict(
        site=site, query_tile=tile, head_pair=head // 2, band=band, visible_keys=live,
        qk_mismatched=int((raw[:, :live] != want_score).sum()),
        p_mismatched=int((prob[:, :live] != want_p).sum()),
        pv_mismatched=int((product != want_product).sum()),
        masked_p_nonzero=int((prob[:, live:] != 0).sum()),
        visible_p_nonzero=int((prob[:, :live] != 0).sum()),
        reference_mass_range=[float(want_mass.min()), float(want_mass.max())],
        device_mass_range=[float(mass.nan_to_num().min()), float(mass.nan_to_num().max())],
        device_mass_finite=int(mass.isfinite().sum()),
        raw_guard=guard.tolist(),
        vector_probe=vector[:, :3, :4].nan_to_num().tolist(),
        first_coefficients=coefficients[:, :4].nan_to_num().tolist(),
        expected_first_coefficients=coeff[[0, ROWS], 0].float().tolist(),
    )
    if link.trace:
        counters = link.workspace[diag_end:].cpu().view(torch.int64).view(-1, 8)[:, :4]
        assert (counters > 0).all(), counters.tolist()
        names = ("score_and_phase_load", "exp_and_mask", "p_scale_and_mass", "p_encode_and_store")
        result["vector_trace_cycles"] = dict(zip(names, counters.sum(0).tolist(), strict=True))
    return result


def check_case(query, shared, cache, scales, kc, vc, sk, sv, force):
    if force:
        query = query.clone()
        query[:, 3].mul_(32)
    shared.prepare_query(query, scales[0], BASELINE, native_q=True)
    result, baseline = torch.empty_like(query), torch.empty_like(query)
    shared.attend(cache, scales, CONTEXT, baseline, BASELINE, observe=True)
    baseline_flags = shared.reject_flags.clone()
    print("FLAGOS_PAGED_PV_LAUNCH", "forced" if force else "normal", flush=True)
    shared.attend(cache, scales, CONTEXT, result, MODE, observe=True)
    torch.npu.synchronize()
    flags = shared.reject_flags.bool()
    print("FLAGOS_PAGED_PV_DEVICE_DONE", tuple(flags.shape), flush=True)
    rejects = ~flags.all(dim=1)
    rows = rejects.view(HEADS // 2, QUERY // ROWS).T.repeat_interleave(ROWS, 0).repeat_interleave(2, 1)

    handoff = check_last_handoff(shared, kc, vc)
    q, k, v, _ = reference_arguments(query, kc, vc, sk, sv, query.device)
    bf16_reference, _ = pytorch_reference(BASELINE)(q, k, v, shared.table, shared.ones, CONTEXT, query.dtype)
    expected, reference_flags = pytorch_int8_pv(q, kc, vc, sv, bf16_reference.cpu())
    samples = torch.cat([result[t:t + ROWS] for t in QUERY_TILES]).cpu()
    sampled_flags = flags.view(HEADS // 2, QUERY // ROWS, 2)
    sampled_flags = sampled_flags[:, [t // ROWS for t in QUERY_TILES], :].transpose(0, 1).cpu()
    return dict(
        same_contract=error(samples, expected),
        bf16_control=error(baseline, bf16_reference),
        finite=bool(torch.isfinite(result).all()),
        rejects=int(rejects.sum()),
        old_flags_equal=bool(flags.equal(baseline_flags.bool())),
        same_contract_flags_equal=bool(sampled_flags.equal(reference_flags)),
        rejected_output_bitwise=bool(result[rows].equal(baseline[rows])),
        sample_tiles=QUERY_TILES,
        handoff=handoff,
    )


def run_rank(rank, out, report, binaries):
    replay = Replay(Path("/real-fixtures"), rank, out.parent)
    assert replay.sha == PINS[rank]
    q, k, v = replay.q, replay.k, replay.v
    device = q.device
    shared = SharedNZPrefill(replay.module, device, out.parent / f"paged-int8-rank{rank}", binaries)
    kc, sk = quantize_channels(k)
    vc, sv = quantize_channels(v)
    scales = sk.to(device), sv.to(device)
    shape = (CONTEXT // C8_PAGE + 1, KV_HEADS, DIM // 32, C8_PAGE, 32)
    cache = tuple(torch.empty(shape, device=device, dtype=torch.int8) for _ in range(2))
    write_prefill((k, v), scales, cache, 64)
    assert compact_codes(cache[0]).equal(kc) and compact_codes(cache[1]).equal(vc)
    shared.prepare_value(cache[1], scales[1], context=CONTEXT)
    candidate = PagedInt8PVLink(shared.links[MODE], cache[1], scales[1], trace=report["vector_trace"])
    shared.links[MODE] = candidate
    record = dict(fixture_sha256=replay.sha, checks={})
    report["ranks"][str(rank)] = record

    cases = (("normal", False),) if candidate.trace else (("normal", False), ("forced_fallback", True))
    for case, force in cases:
        check = check_case(q, shared, cache, scales, kc, vc, sk, sv, force)
        print("FLAGOS_PAGED_PV_CHECK", rank, case, check, flush=True)
        record["checks"][case] = check
        save(out, report)
        assert check["finite"] and check["same_contract"]["complete"] < .01, check
        assert check["bf16_control"]["complete"] < .01, check
        assert check["old_flags_equal"] and check["same_contract_flags_equal"] and check["rejected_output_bitwise"], check
        assert (check["rejects"] > 0) == force, check
    if candidate.trace:
        return

    begin = CONTEXT - QUERY
    shared.prepare_query(q, scales[0], BASELINE, native_q=True)
    ready_vendor, complete_vendor = full_context_cann_calls(replay)
    outputs = {name: [torch.empty_like(q), torch.empty_like(q)] for name in (BASELINE, MODE)}

    def complete(mode, result):
        write_prefill((k[begin:], v[begin:]), scales, cache, 64, begin=begin)
        if mode == BASELINE:
            shared.prepare_value(cache[1], scales[1], context=CONTEXT, begin=begin)
        return shared.run(q, cache, scales, CONTEXT, result, mode, native_q=True)

    graphs = {"ready_cann": capture(ready_vendor), "complete_cann": capture(complete_vendor)}
    for name, (ready, written) in outputs.items():
        graphs[f"ready_{name}"] = capture(lambda: shared.attend(cache, scales, CONTEXT, ready, name))
        graphs[f"complete_{name}"] = capture(lambda: complete(name, written))
    timings = graph_samples(graphs, ROUNDS)
    assert all(ready.equal(written) for ready, written in outputs.values())
    record["medians_ms"] = {name: median(values) for name, values in timings.items()}
    record["samples_ms"] = timings
    record["paired_savings"] = {
        control: savings_between(timings, f"complete_{control}", f"complete_{MODE}")
        for control in (BASELINE, "cann")
    }
    record["candidate_captures"] = candidate.launches
    print("FLAGOS_PAGED_PV_TIMINGS", rank, record["medians_ms"], record["paired_savings"], flush=True)
    save(out, report)
    if rank == 0:
        record["profiles"] = {}
        for name in (BASELINE, MODE):
            record["profiles"][name] = {}
            for metric in ("PipeUtilization", "MemoryAccess"):
                row, = profile_graph(graphs[f"ready_{name}"], out.parent / "profiles" / name / metric, metric)
                row["kernels"] = {key: value for key, value in row["kernels"].items()
                                  if "token_prefill_carried" in key}
                assert row["kernels"], row
                record["profiles"][name][metric] = row
                save(out, report)


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    assert torch.npu.device_count() == 1
    torch.set_num_threads(2)
    binaries = {
        BASELINE: Path("/shared-scalar/shared-s8.o"),
        MODE: Path("/schedule/paged-int8-pv.o"),
    }
    pins = {name: sha256(path.read_bytes()).hexdigest() for name, path in binaries.items()}
    assert pins[BASELINE] == BASELINE_SHA and pins[BASELINE] != pins[MODE]
    report = dict(
        completed=False, binary_sha256=pins, context=CONTEXT, query=QUERY, ranks={},
        rounds=ROUNDS, hardware=dict(logical_die=2),
        scope="C8 write of new 8K KV, Q fold, paged INT8 QK and PV, unchanged guarded fallback, BF16 output",
        int8_workspace_bytes=WORKSPACE_BYTES,
        vector_trace=(Path("/schedule") / "timing-enabled").is_file(),
    )
    for rank in ((0,) if report["vector_trace"] else (0, 1)):
        run_rank(rank, out, report, binaries)
    report["completed"] = True
    save(out, report)
    print("FLAGOS_PAGED_PV_COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
