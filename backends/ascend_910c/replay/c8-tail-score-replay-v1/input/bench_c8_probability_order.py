"""A/B the BF16 probability workspace on real 24K and 32K KV inputs."""

from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys
from types import SimpleNamespace

import torch
import torch_npu

from bench_paired_fixpipe import BASELINE, BASELINE_SHA, eligible, savings_between, verify
from bench_shared_joint_kv import quantize_channels
from bench_shared_main_k import PINS
from c8_prefill_source import write_prefill
from c8_shared_prefill import C8_PAGE, CONTEXT, DIM, HEADS, KV_HEADS, PAGE, QUERY, SharedNZPrefill
from profile_shared_attention_core import profile_graph
from replay_fallback import Replay, capture, graph_samples
from test_writeback import cann_calls as full_context_cann_calls


MID = 24576
MID_PINS = (
    "3390f9a93d30249bcd4e83269b51e65b335f32c366de8dc7634337c0f9cd7dd5",
    "0f27c9cbcae59b3978b47206094e253e19c5a76a677ddab8306897515e60c0b1",
)
CANDIDATES = {
    "launch_order": ("probability-launch-order.o", "index BF16 probability workspace by the launch tile number"),
    "ready_before_mass": ("probability-early-ready.o", "notify Cube when both P stores finish, before row mass"),
    "key_bulk": ("key-bulk.o", "load one K256 from C8; issue each K128 matmul, score and readiness separately"),
    "key_two": ("key-two.o", "use the same native QK and retained Q with two C8 K128 reads"),
    "q_load3d": ("key-3d.o", "move the whole INT8 Q tile from L1 NZ to L0A ZZ in one Load3Dv2"),
    "q_load3d_hoisted": ("key-3d-hoisted.o", "configure the INT8 Q Load3Dv2 once per query tile"),
    "q_packed": ("key-packed.o", "write the L1 Q tile in ZZ once and use a single repeated Load2D"),
    "exp_direct": ("exp-direct.o", "calculate the same FP32 exponent in the resized vector workspace"),
    "exp_lut": ("exp-lut.o", "reuse 256 FP32 exponent entries per Q row for every visible K page"),
    "wide_late": ("wide_late.o", "publish both steady score events after the right K128 score"),
    "wide_pair": ("wide_pair.o", "share K256 between both query halves and publish both scores together"),
    "wide_flag": ("wide_flag.o", "use UnitFlag for the two M64xN256 multiplies and their Fixpipe copies"),
    "core_slots": ("core_slots.o", "one pair of score and probability buffers per physical Cube slot"),
    "logical_signal": ("logical_signal.o", "add the same Cube slot handoff with the original logical buffer indexing"),
    "persistent_slots": ("persistent_slots.o", "24 MIX sites each reuse a score/probability slot across query tiles"),
    "persistent_logical": ("persistent_logical.o", "same 24 persistent sites with per-query-tile score and probability slots"),
    "p_read": ("p_read.o", "retain a constant interior BF16 probability tile in L1"),
    "p_roundtrip": ("p_roundtrip.o", "retain a constant interior probability tile and skip recurring Vector P stores"),
    "p_split_late": ("p_split_late.o", "split the 64 KiB P copy after the original readiness event"),
    "p_split_early": ("p_split_early.o", "read the left 32 KiB P while Vector generates the right page"),
    "p_split_extra_wait": ("p_split_extra_wait.o", "drain the extra left event after the original right event"),
}
ROUNDS = 24
METRICS = ("PipeUtilization", "MemoryAccess")


def save(path, report):
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def middle(rank):
    path = Path("/mid-fixtures") / f"rank{rank}-layer2-kv{MID}.pt"
    digest = sha256(path.read_bytes()).hexdigest()
    assert digest == MID_PINS[rank]
    data = torch.load(path, map_location="cpu", weights_only=True)
    assert (data["rank"], data["layer"], data["context"], data["query_count"]) == (rank, 2, MID, QUERY)
    q, k, v = (data[name] for name in ("query", "key", "value"))
    assert q.shape == (QUERY, HEADS, DIM) and k.shape == v.shape == (MID, KV_HEADS, DIM)
    assert all(tensor.dtype == torch.bfloat16 and tensor.is_contiguous() for tensor in (q, k, v))
    pages = data["table"].flatten().long()
    slots = (pages[:, None] * PAGE + torch.arange(PAGE)).flatten()
    assert pages.numel() == pages.unique().numel() == MID // PAGE
    assert slots[-QUERY:].equal(data["slots"].long())
    return SimpleNamespace(q=q.npu(), k=k.npu(), v=v.npu(), pages=pages, sha=digest)


def mid_context_cann_calls(samples, slot_dtype, context=MID):
    q, k, v = (row.to(torch.float16) for row in (samples.q, samples.k, samples.v))
    pages = samples.pages.long()
    pool = max(768, int(pages.max()) + 1)
    shape = (pool, PAGE, KV_HEADS, DIM)
    kp, vp = (torch.zeros(shape, device=q.device, dtype=q.dtype) for _ in range(2))
    slots = (pages[:, None] * PAGE + torch.arange(PAGE)).flatten().to(device=q.device, dtype=slot_dtype)
    table = pages.to(torch.int32).view(1, -1).to(q.device)
    mask = torch.ones((2048, 2048), device=q.device, dtype=torch.bool).triu(1)

    def write(interval):
        torch_npu._npu_reshape_and_cache(key=k[interval], value=v[interval], key_cache=kp,
                                       value_cache=vp, slot_indices=slots[interval])

    for begin in range(0, context, QUERY):
        write(slice(begin, begin + QUERY))

    def ready():
        return torch_npu.npu_fused_infer_attention_score(
            q, kp.flatten(2), vp.flatten(2), block_table=table, block_size=PAGE, input_layout="TND",
            atten_mask=mask, num_heads=HEADS, num_key_value_heads=KV_HEADS, scale=DIM ** -0.5,
            actual_seq_lengths=[QUERY], actual_seq_lengths_kv=[context], sparse_mode=3,
        )[0]

    def full():
        write(slice(context - QUERY, context))
        return ready()

    return ready, full


def counter_case(graph, location, metric):
    captures = profile_graph(graph, location, metric)
    assert len(captures) == 1
    data = captures[0]
    matches = [entry for name, entry in data["kernels"].items() if "token_prefill_carried" in name]
    assert len(matches) == 1 and matches[0]["count"] == 3
    return dict(csv=data["csv"], sha256=data["sha256"], counters=matches[0]["median_counters"])


def trial(rank, context, replay, shared, record, output, report, candidate, companions):
    variants = (*companions, candidate)
    modes = (BASELINE, *variants)
    fixture = middle(rank) if context == MID else replay
    assert fixture.sha == (MID_PINS if context == MID else PINS)[rank]
    bound = candidate in ("p_read", "p_roundtrip")
    if bound:
        fixture = SimpleNamespace(q=torch.zeros_like(fixture.q), k=fixture.k, v=fixture.v, sha=fixture.sha)
    q, k, v = fixture.q, fixture.k, fixture.v
    shape = (CONTEXT // C8_PAGE + 1, KV_HEADS, DIM // 32, C8_PAGE, 32)
    packed = tuple(torch.empty(shape, device=q.device, dtype=torch.int8) for _ in range(2))
    kc, sk = quantize_channels(k)
    vc, sv = quantize_channels(v)
    scales = sk.to(q.device), sv.to(q.device)
    padding = torch.zeros((CONTEXT - context, KV_HEADS, DIM), dtype=torch.int8)
    kc, vc = torch.cat((kc, padding)), torch.cat((vc, padding))
    write_prefill((k, v), scales, packed, 64)
    shared.prepare_value(packed[1], scales[1], context=context)
    record.update(fixture_sha256=fixture.sha, checks={})
    cases = (("zero_query", False),) if bound else (("normal", False), ("forced_fallback", True))
    for name, force in cases:
        checks = verify(fixture, shared, packed, scales, kc, vc, variants, force=force, context=context,
                        log_variants=candidate in ("exp_lut", "wide_pair", "wide_flag"))
        record["checks"][name] = checks
        save(output, report)
        print("FLAGOS_C8_ORDER_CHECK", rank, context, name, checks[candidate]["complete"], flush=True)
    assert all(eligible(record["checks"], arm) for arm in modes), record["checks"]
    shared.prepare_query(q, scales[0], BASELINE, native_q=True)
    begin = context - QUERY

    def complete(mode, out):
        write_prefill((k[begin:], v[begin:]), scales, packed, 64, begin=begin)
        shared.prepare_value(packed[1], scales[1], context=context, begin=begin)
        return shared.run(q, packed, scales, context, out, mode, native_q=True)

    outputs, calls = {}, {}
    for mode in modes:
        outputs[mode] = (torch.empty_like(q), torch.empty_like(q))
        calls[f"ready_{mode}"] = partial(shared.attend, packed, scales, context, outputs[mode][0], mode)
        calls[f"complete_{mode}"] = partial(complete, mode, outputs[mode][1])
    if not bound:
        vendor = mid_context_cann_calls(fixture, replay.slots.dtype) if context == MID else full_context_cann_calls(replay)
        calls["ready_cann"], calls["complete_cann"] = vendor
    graphs = {arm: capture(launch) for arm, launch in calls.items()}
    samples = graph_samples(graphs, ROUNDS)
    assert all(out.equal(outputs[BASELINE][0]) for group in outputs.values() for out in group)
    record.update(
        timings_ms={mode: median(times) for mode, times in samples.items()},
        paired_savings={boundary: savings_between(samples, f"{boundary}_{BASELINE}", f"{boundary}_{candidate}")
                        for boundary in ("ready", "complete")},
        samples_ms=samples,
    )
    if companions:
        record["companion_savings"] = {
            mode: {boundary: savings_between(samples, f"{boundary}_{mode}", f"{boundary}_{candidate}")
                   for boundary in ("ready", "complete")}
            for mode in companions
        }
    print("FLAGOS_C8_ORDER_TIMING", rank, context, record["timings_ms"], record["paired_savings"], flush=True)
    save(output, report)
    if rank == 0:
        record["profiles"] = {}
        for mode in modes:
            record["profiles"][mode] = {}
            metrics = (*METRICS, "L2Cache") if candidate in ("core_slots", "persistent_slots") else METRICS
            for metric in metrics:
                where = output.parent / "profiles" / str(context) / mode / metric
                record["profiles"][mode][metric] = counter_case(graphs[f"ready_{mode}"], where, metric)
                save(output, report)
                print("FLAGOS_C8_ORDER_PROFILE", rank, context, mode, metric, flush=True)


@torch.inference_mode()
def main(output, candidate="launch_order", *companions):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(2)
    assert torch.npu.device_count() == 1
    _, change = CANDIDATES[candidate]
    binaries = {
        BASELINE: Path("/shared-scalar/shared-s8.o"),
        **{name: Path("/schedule") / CANDIDATES[name][0] for name in (*companions, candidate)},
    }
    pins = {arm: sha256(path.read_bytes()).hexdigest() for arm, path in binaries.items()}
    assert pins[BASELINE] == BASELINE_SHA and pins[candidate] != BASELINE_SHA
    report = dict(
        completed=False, die=2, layer=2, rounds=ROUNDS, query_tokens=QUERY, binary_sha256=pins, ranks={},
        ready="prepared Q and V through complete attention and guarded fallback",
        complete="8K KV write, V expansion, Q folding and attention output",
        intervention=change,
    )
    if candidate in ("p_read", "p_roundtrip"):
        report["query_override"] = "zero Q for every timed and correctness case; captured K and V retained"
    for rank in range(2):
        replay = Replay(Path("/real-fixtures"), rank, output.parent)
        shared = SharedNZPrefill(replay.module, replay.q.device, output.parent / f"order-rank{rank}", binaries)
        group = report["ranks"][str(rank)] = {}
        for context in (MID, CONTEXT):
            record = group[str(context)] = {}
            trial(rank, context, replay, shared, record, output, report, candidate, companions)
    report["completed"] = True
    save(output, report)
    print("FLAGOS_C8_ORDER_COMPLETE", flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
