"""Measure complete Prefill MoE on paired, private graph inputs. No case data is published."""

import argparse
import functools
import json
import math
from pathlib import Path

import torch
from bench_five import paired
from moe_next import MODES, chain
import gate_panel
from backends.hygon_bw1000.prefill_moe import gate_weight_column_order


def compiled_instructions(k):
    # These are static occurrences in the actual emitted program.
    import collections
    asm=k.asm
    name=next((n for n in ("amdgcn","gcn","asm") if n in asm),None)
    if not name:
        return dict(available=sorted(asm),static={})
    out=collections.Counter()
    for line in asm[name].splitlines():
        op=(line.strip().split() or [""])[0]
        if op.startswith(("global_load", "buffer_load", "flat_load", "v_mmac", "ds_read",
                          "ds_write", "v_dot", "v_perm", "s_barrier", "s_wait")):
            out[op]+=1
    return dict(available=[name],static=dict(out))


def integer_mm(a, w):
    # Pure PyTorch oracle. Each dot is split into 512 signed 8-bit products.
    # The absolute sum bound 512 * 128**2 < 2**24 makes every FP32 addition
    # exact regardless of summation order. Join the partial sums in INT32.
    out = None
    for i in range(0, a.shape[1], 512):
        p = (a[:, i:i+512].float() @ w[:, i:i+512].float().t()).to(torch.int32)
        out = p if out is None else out + p
    return out.float()


def oracle(d):
    # Paired physical columns -> logical gate and up. The projection is
    # rounded before SwiGLU and the product is rounded again before coding.
    xs, order = d["xs"].flatten(), d["order"]
    w = gate_weight_column_order(d["w"], packed=False)
    ws = gate_weight_column_order(d["ws"], packed=False)
    down = torch.empty_like(d["down"])
    row_codes, row_scales = torch.empty_like(d["mid"]), torch.empty_like(d["scale"])
    start = 0
    for e, count in enumerate(d["counts"].tolist()):
        if count == 0:
            continue
        rows = slice(start, start + count)
        idx = order[rows] // 8
        gate, up = (integer_mm(d["x"][idx], w[e]) * xs[idx, None] * ws[e].reshape(1, -1)
                    ).bfloat16().float().chunk(2, dim=1)
        y = (gate * up * torch.reciprocal(1. + torch.exp(-gate))).bfloat16().float()
        s = y.abs().amax(-1) * (1. / 127.)
        row_scales[rows] = s
        codes = (y / torch.where(s > 0, s, 1.)[:, None]).round().clamp(-127, 127).to(torch.int8)
        row_codes[rows] = codes
        down[rows] = (integer_mm(codes, d["dw"][e]) * s[:, None] *
                      d["dws"][e].reshape(1, -1)).bfloat16()
        start += count
    assert start == 65536
    y = down[d["inverse"].long()].float().view(8192, 8, 2048)
    y = ((y * d["weights"].float().view(8192, 8, 1)).sum(1) * d["factor"]).bfloat16()
    return row_codes, row_scales, down, y


def l2(a, b):
    err = torch.linalg.vector_norm(a.float() - b.float()) / torch.linalg.vector_norm(b.float()).clamp_min(1e-20)
    return float(err.item())


def compare(d, oracle_data, outputs, full):
    rc, rs, rd, ro = oracle_data
    checks = {}
    for name, out in outputs.items():
        codes, scale, down = out[:3]
        if MODES[name][0]:
            down = down[d["order"]]
        exact_codes = torch.equal(codes, d["mid"]) and torch.equal(scale, d["scale"])
        exact_down = torch.equal(down, d["down"])
        fail = {}
        if not exact_codes or not exact_down:
            fail.update(changed_codes=int((codes != d["mid"]).sum()),
                        vs_live=l2(down, d["down"]))
        stats = dict(codes_and_scales_exact=exact_codes, down_exact=exact_down,
                     recovered_l2=l2(codes.float() * scale[:, None], rc.float() * rs[:, None]),
                     down_l2=l2(down, rd), **fail)
        if full:
            stats.update(out_exact=torch.equal(out[3], d["out"]), out_l2=l2(out[3], ro),
                         out_vs_live=l2(out[3], d["out"]))
        checks[name] = stats
    return checks


def one(path, args):
    raw = torch.load(path, weights_only=True, map_location="cpu")
    d = {k: t.cuda() if isinstance(t, torch.Tensor) else t for k, t in raw.items()}
    del raw
    print(path.name, {k: (list(t.shape), str(t.dtype)) for k, t in d.items() if isinstance(t, torch.Tensor)}, flush=True)
    assert torch.equal(d["inverse"][d["order"]], torch.arange(65536, device="cuda", dtype=torch.int32))
    ref = oracle(d)
    from moe_stream import STREAMS, gate
    from down_stream import DOWN, direct
    from moe_next import binary_id, mix_kernel
    code = None
    kernels = {}
    panels = {}
    proof = {}
    packed = {}
    import down_stream as ds
    down_weight = {}
    down_views = {}
    for v in args.variants:
        arm = v.removesuffix("_mix")
        if arm in ds.DOWN_PANELS:
            down_layout = ds.spec(arm)
            if down_layout not in down_weight:
                down_weight[down_layout] = ds.weight(d["dw"],down_layout)
                assert torch.equal(ds.weight(down_weight[down_layout],down_layout,True),d["dw"])
            down_views[v] = down_weight[down_layout]
            if arm not in kernels:
                y,k = direct(d["mid"],down_views[v],d["scale"],d["dws"],d["counts"],arm)
                assert torch.equal(y,d["down"])
                kernels[arm]=binary_id(k)
                proof[arm]=compiled_instructions(k)
            arm = "pack4_kn" if arm in ds.DIRECT_DOWN else "p16n"
        if arm in gate_panel.PANELS:
            layout, reorder = gate_panel.PANELS[arm]
            layout_id = gate_panel.LAYOUTS.get(arm,(1536,64))
            if reorder and layout_id not in packed:
                packed[layout_id] = gate_panel.weight(d["w"],layout_id)
                assert torch.equal(gate_panel.original(packed[layout_id],layout_id),d["w"])
            panels[v] = packed[layout_id] if reorder else d["w"]
            if arm not in kernels:
                c,s,k,transform = gate_panel.apply(d["x"],panels[v],d["xs"],d["ws"],
                                                  d["counts"],d["order"],arm)
                assert torch.equal(c, d["mid"]) and torch.equal(s, d["scale"])
                kernels[arm] = binary_id(k)
                proof[arm]=compiled_instructions(k)
                if arm=="palign":
                    # One launch for a layout-identical, unhinted ISA control.
                    u,check_s,k0,_=gate_panel.apply(d["x"],panels[v],d["xs"],d["ws"],
                                              d["counts"],d["order"],arm,style=0)
                    assert torch.equal(u,c) and torch.equal(check_s,s)
                    proof["unhinted"]=dict(**binary_id(k0),**compiled_instructions(k0))
                if transform is not None:
                    kernels[f"{arm}_activation"] = binary_id(transform)
        if v in STREAMS:
            c, s, k = gate(d["x"], d["w"], d["xs"], d["ws"], d["counts"], d["order"], v)
            kernels[v] = binary_id(k)
            assert torch.equal(c, d["mid"]) and torch.equal(s, d["scale"])
        if v in DOWN:
            y, k = direct(d["mid"], d["dw"], d["scale"], d["dws"], d["counts"], v)
            kernels[v] = binary_id(k)
            assert torch.equal(y, d["down"])
    if "mix256" in args.variants:
        out = torch.empty_like(d["out"])
        code = binary_id(mix_kernel(d["down"], d["weights"], d["inverse"], out, d["factor"], 256))
        assert torch.equal(out, d["out"])
    payload = {k: d[k] for k in ("x", "w", "xs", "ws", "counts", "order", "dw", "dws", "weights", "factor")}
    record = dict(kernels=kernels, mix256=code, index=d["call"], routes=65536, cols=768, outputs=8192 * 2048,
                  gate_padding=int(((d["counts"] + 63) // 64).sum() * 64) - 65536,
                  down_padding=int(((d["counts"] + 127) // 128).sum() * 128) - 65536)
    if proof:
        record["static_isa"]=proof
    if any(name.startswith("short_") for name in args.variants):
        rem = d["counts"] % 128
        short = int(((rem > 0) & (rem <= 64)).sum())
        assert 64 * short == record["down_padding"] - record["gate_padding"]
        # The short-wide arm has half the active workgroups on these
        # residual rows. The total number of weight bytes is unchanged.
        record["uniform_rows"] = record["down_padding"] + 65536
        record["short_rows"] = record["gate_padding"] + 65536
        record["short_tiles"] = short
    for mix in (False, True):
        variants = args.variants if mix else [k for k in args.variants if MODES[k][1] == 0]
        funcs = {name: functools.partial(chain, **{**payload, "w":panels.get(name,d["w"]),
                                                  "dw":down_views.get(name,d["dw"])},
                                         name=name, mix=mix) for name in variants}
        timing, outs = paired(funcs, burst=args.burst, rounds=args.rounds)
        checks = compare(d, ref, outs, mix)
        key = "with_mix" if mix else "through_down"
        record[key] = dict(time=timing, check=checks)
        print(key, timing["median_us"], checks["control"], flush=True)
        del outs
    if any(v in args.variants for v in ("wide8","tall8","octet","square4_rows")):
        record["panels"] = {}
        for name in ("square","octet","wide8","tall8","square4_rows"):
            if name not in args.variants:
                continue
            rows, part, group, _ = STREAMS[name]
            tiles = int(((d["counts"] + rows - 1)//rows).sum().item())
            record["panels"][name] = dict(
                active_ctas=tiles*6*part, active_rows=tiles*rows, group=group,
                x_logical_bytes=tiles*rows*6*part*2048, weight_logical_bytes=tiles*1536*2048,
                dot_ops=tiles*rows*1536*2048*2)
    if args.parts:
        from moe_breakdown import detail
        record["parts"]=detail(d,args)
    return record


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", choices=list(MODES), nargs="+", default=list(MODES))
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--burst", type=int, default=2)
    parser.add_argument("--one", action="store_true")
    parser.add_argument("--parts", action="store_true", help="Separate timings for the 768-wide encoder and complete chain")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert torch.cuda.device_count() == 1 and "control" in args.variants
    base = Path("/cases")
    index = json.loads((base / "index.json").read_bytes())
    cases = sorted(base.glob("block*-layer*.pt"))
    assert index["graph_replays"] == 127 and len(cases) == 4
    study = dict(source=index, complete=False, args=vars(args), tests=[])
    out = Path("moe.json")
    for path in (cases[:1] if args.one else cases):
        study["tests"].append(one(path, args))
        out.write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")
    valid = {}
    for name in args.variants:
        stats = [r["with_mix"]["check"][name] for r in study["tests"]]
        valid[name] = all(all(math.isfinite(s[k]) and s[k] < .01
                              for k in ("out_l2", "recovered_l2", "down_l2")) for s in stats)
    study["correct"] = valid
    assert valid["control"] and all(
        all(t["with_mix"]["check"]["control"][k] for k in ("codes_and_scales_exact", "down_exact", "out_exact"))
        for t in study["tests"]
    )
    study["complete"] = True
    out.write_text(json.dumps(study, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
