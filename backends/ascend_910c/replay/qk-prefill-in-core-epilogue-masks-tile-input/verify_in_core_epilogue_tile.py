"""Check the mixed-kernel output and flags with the existing frozen tile inputs."""
import json
from pathlib import Path
from statistics import median

import torch
import torch_npu

from diagnose_prefix import loaded
from page_pair_plan import pack_page_pairs
from profile_p_pack import timed_arms
from quant_attention import attention_ascend_carried as carried
from quant_attention.reference import relative_l2
from trace_carried import HEADS, KEYS, KV_HEADS, PAGE, QUERY, ROWS, SCALE
from verify_headwise import capture
from profile_av_qdq import digest


RESULT = Path("/result")
CONTROL = Path("/packed/packed-index.o")
FACTORY_SHA = "22909e660e5c46f658a5cd680e23877964123ada1d5caff0526ee001a2f8dee2"
OUTPUT_MODES = {"fp16": torch.float16, "bf16": torch.bfloat16}


def reference(data, table, context, query_scales, value_scale, dtype):
    pairs = (context + ROWS // 2 + 2 * PAGE - 1) // (2 * PAGE)
    page_ids = table[0, :2 * pairs].long()
    mapped = (page_ids >= 0) & (page_ids < 256)
    physical = torch.where(mapped, page_ids, 0)
    keys = data["k"][physical, 0].float().reshape(-1, PAGE)
    scale = (data["ks"][physical, 0].flatten().contiguous() / 64).view(torch.int32)
    scale = scale.bitwise_and(-8192).view(torch.float32)
    scores = ((data["q"].float() @ keys.T) * scale[None, :]).half()
    logits = (scores * (query_scales * (SCALE * 64)).half()[:, None]).float()
    visible = mapped.repeat_interleave(PAGE)[None, :] & (
        torch.arange(2 * pairs * PAGE)[None, :] <= torch.arange(ROWS)[:, None] // 2 + context
    )
    weights = logits.masked_fill(~visible, -torch.inf).exp().reshape(ROWS, pairs, 2, PAGE)
    den = weights.sum(dim=2).sum(dim=-1).sum(dim=-1)
    has_key = mapped[:(context + 64 + PAGE - 1) // PAGE].any().item()
    acceptable = ((den >= carried.FIXED_ANCHOR_MIN_MASS) & (den <= carried.FIXED_ANCHOR_MAX_MASS))
    acceptable = acceptable.reshape(2, 64).all(dim=1) | (not has_key)
    acceptable &= 0.0 < value_scale <= carried.FIXED_ANCHOR_V_SCALE_LIMIT
    weights = weights.bfloat16().float().reshape(ROWS, pairs, 2 * PAGE)
    numerator = (weights.transpose(0, 1) @ data["v"][0, 0, :pairs].float()).sum(0)
    normalization = (1.0 / torch.where(den > 0.0, den, 1.0)) * value_scale
    expected = (numerator * normalization[:, None]).to(dtype)
    return expected, acceptable


def prepare(data, mode, context, page_change=None, hot=False, value_scale=0.0275):
    table = data["table"].clone()
    if page_change == "all_missing":
        table.fill_(-1)
    elif page_change == "swap":
        table[:, 0:2].copy_(table[:, 0:2].flip(1))
    elif page_change is not None:
        logical, physical = page_change
        table[0, logical] = physical
    qs = data["qs"].clone()
    if hot:
        qs[:64] *= 1024

    device = torch.device("npu:0")
    query = torch.full((QUERY, HEADS, PAGE), 91, dtype=torch.int8, device=device)
    query[:64, :2, :].copy_(data["q"].view(64, 2, PAGE))
    raw_qs = torch.full((QUERY, HEADS), 0.75, dtype=torch.float32, device=device)
    raw_qs[:64, :2].copy_(qs.view(64, 2))
    words = (data["ks"].float().contiguous() / 64).view(torch.int32)
    words = words.bitwise_and(-8192).long().view(torch.float32).npu()
    k, v, ks, offsets = (data[name].npu() for name in ("k", "v", "ks", "offsets"))
    lengths = torch.tensor([QUERY + context], dtype=torch.int32, device=device)
    scores = torch.empty((65536,), dtype=torch.int32, device=device)
    probabilities = torch.empty((65536,), dtype=torch.bfloat16, device=device)
    anchor = torch.empty((ROWS,), dtype=torch.float32, device=device)
    den = torch.empty_like(anchor)
    num = torch.empty((ROWS, PAGE), dtype=torch.float32, device=device)
    plan = torch.zeros((136,), dtype=torch.int32, device=device)
    plan[:128].copy_(pack_page_pairs(table.npu()))
    scale_bits = torch.tensor([value_scale, 0.0625], dtype=torch.float32).view(torch.int32)
    plan[128:130].copy_(scale_bits)
    first = torch.where((table >= 0) & (table < 256), torch.arange(256), 256).min().item()
    plan[130] = first
    dtype = OUTPUT_MODES.get(mode, torch.float16)
    output = torch.full((65, HEADS, PAGE), -13, dtype=dtype, device=device)
    flags = torch.full((2, 16), -5, dtype=torch.int32, device=device)
    raw_args = (
        query, k, v.bfloat16(), raw_qs, ks, plan, lengths, offsets, scores, probabilities, anchor, den,
        num, 0, QUERY // 64, 32, QUERY, KEYS, QUERY, HEADS, KV_HEADS, 256, table.stride(0), table.shape[1],
        table.shape[1] // 2, SCALE, carried.FIXED_ANCHOR_PROBABILITY_BITS,
    )
    grid = (1, 1, 1)
    factory = carried.token_prefill_carried.warmup(
        *raw_args, grid=grid, num_warps=4, num_stages=1, multibuffer=False,
        disable_auto_inject_block_sync=True,
    )
    from hashlib import sha256
    assert sha256(factory.asm["npubin"]).hexdigest() == FACTORY_SHA
    binary = CONTROL if mode == "control" else RESULT / f"epilogue-{mode}.o"
    kernel = loaded(factory, binary)
    assert sha256(kernel.asm["npubin"]).hexdigest() == digest(binary)

    def invoke():
        if mode == "control":
            kernel[grid](*raw_args[:4], words, *raw_args[5:])
        else:
            kernel[grid](*raw_args[:4], words, *raw_args[5:10], output.view(torch.float32),
                         flags.view(torch.float32), *raw_args[12:])

    return invoke, (output, flags, plan), (table, qs)


def check(data, mode, name, context, page_change=None, hot=False, value_scale=0.0275):
    print("FLAGOS_FUSED_EPILOGUE_TILE", mode, name, flush=True)
    invoke, (output, flags, plan), (table, qs) = prepare(data, mode, context, page_change, hot, value_scale)
    invoke()
    torch.npu.synchronize()
    expected, flags_ref = reference(data, table, context, qs, value_scale, OUTPUT_MODES[mode])
    observed = output.cpu()
    raw_masks = flags.cpu()[:, [0, 1, 8, 9]]
    got_flags = (raw_masks == -1).all(dim=1)
    assert torch.equal(got_flags, flags_ref), (name, mode, got_flags, raw_masks)
    rows = observed[:64, :2].reshape(2, 64, PAGE)
    valid = flags_ref[:, None, None].expand_as(rows)
    error = relative_l2(rows[valid], expected.view_as(rows)[valid]) if valid.any().item() else 0.0
    assert error < 0.01, (name, mode, error, rows.flatten()[:8], expected.flatten()[:8])
    if not 0.0 < value_scale <= carried.FIXED_ANCHOR_V_SCALE_LIMIT:
        assert (rows == -13).all().item()
    assert (observed[:64, 2:] == -13).all().item() and (observed[64:] == -13).all().item()
    if hot:
        assert flags_ref.tolist() == [False, True], flags_ref
    if name == "dense":
        saved = observed.clone()
        graph = capture(invoke)
        kept_scale = plan[128].clone()
        output.fill_(-13)
        plan[128] = 0
        graph()
        torch.npu.synchronize()
        assert (flags == 0).all().item() and (output == -13).all().item()
        plan[128].copy_(kept_scale)
        graph()
        torch.npu.synchronize()
        assert torch.equal(output.cpu(), saved) and (flags[:, [0, 1, 8, 9]] == -1).all().item()
    return {"name": name, "relative_l2": error, "flag": flags_ref.tolist(), "same_graph_scale_restore": name == "dense"}


@torch.inference_mode()
def main():
    torch.npu.set_device(0)
    data = torch.load("/staged/tile_inputs.pt", map_location="cpu", weights_only=True)
    modes = (RESULT / "compiled-epilogue-arms.txt").read_text().splitlines()
    assert modes and set(modes) <= set(OUTPUT_MODES)
    scenarios = (
        ("dense", 896),
        ("swapped", 896, "swap"),
        ("odd_pair", 640),
        ("missing_left", 960, (6, -1)),
        ("out_of_range_right", 960, (7, 256)),
        ("no_mapped_key", 896, "all_missing"),
        ("rejected_first_subblock", 896, None, True),
        ("zero_scale", 896, None, False, 0.0),
        ("infinite_scale", 896, None, False, float("inf")),
        ("long_context", 24576),
    )
    checks = {arm: [check(data, arm, *case) for case in scenarios] for arm in modes}
    trials = {}
    for context in (896, 24512):
        graphs = {}
        for arm in ("control", *modes):
            invoke, owned, inputs = prepare(data, arm, context)
            graphs[arm] = capture(invoke)
        samples = timed_arms(graphs, rounds=24)
        trials[str(context)] = {"median_ms": {arm: median(row) for arm, row in samples.items()},
                                "samples_ms": samples}
    report = {"checks": checks, "timing": trials,
              "binaries_sha256": {arm: digest(RESULT / f"epilogue-{arm}.o") for arm in modes}}
    (RESULT / "epilogue-tile-report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
