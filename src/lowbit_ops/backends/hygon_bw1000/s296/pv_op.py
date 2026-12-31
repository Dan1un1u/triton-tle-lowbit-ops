"""Paired graph replay on the frozen FP16 case or captured model BF16 inputs."""

import argparse
import json
from pathlib import Path

import torch
from bench_five import paired
from operator_base import Fixture, distance
from pv_stage import Native, fit, pack, policy
from risk import width


class Candidate:
    def __init__(self, f, native, tail, variant):
        self.f = f
        self.native = native
        self.variant = variant
        self.tail = tail
        self.out = torch.empty_like(f.q)
        self.flags = native.flags(f.q.device)
        self.prepared = self.prepare(f.q8)

    def prepare(self, query):
        f = self.f
        return pack(
            query,
            f.key,
            f.val,
            f.table,
            f.length,
            f.keys,
            self.tail,
            fit(f.val, f.table, self.variant, f.keys),
            self.variant,
        )

    def main(self):
        return self.native.launch(
            self.f.geometry, self.prepared, self.out, self.flags, self.tail, self.variant
        )

    def __call__(self, full=True):
        f = self.f
        if full:
            f.extend()
            ops, geo = self.prepare(f.encode()), f.check()
        else:
            ops, geo = self.prepared, f.geometry
        return self.native.complete(
            geo,
            ops,
            self.out,
            self.flags,
            self.tail,
            self.variant,
            f.key,
            f.val,
            f.table,
            f.length,
            f.offsets,
        )


def screen(f, native, variants, tail, rounds, extras=False):
    methods = f.controls()
    old = f.frozen(False).clone()
    report = {}
    objects = {}
    for var in variants:
        c = Candidate(f, native, tail, var)
        objects[var] = c
        ready = c(False).clone()
        complete = c().clone()
        same = torch.equal(ready, complete)
        report[var] = dict(
            wave=policy(var),
            flags=int(torch.count_nonzero(c.flags)),
            full_matches_ready=same,
            delta=distance(complete, old),
        )
        from risk import SAME_CODES
        if var in SAME_CODES:
            assert 1246 in objects
            src=objects[1246]().clone()
            delta=(complete.view(torch.int16)!=src.view(torch.int16)).sum().item()
            report[var]["different_bits_from_1246"]=int(delta)
            assert delta==0, (var,delta)
        print("screen", var, report[var], flush=True)
        if not same or not torch.isfinite(complete).all() or int(torch.count_nonzero(c.flags)) > 4096:
            report[var]["rejected"] = "nonfinite, ready/full mismatch or abnormal fallback rate"
            print("reject", var, flush=True)
            continue
        methods[f"pv{var}_full"] = c
        methods[f"pv{var}_ready"] = lambda c=c: c(False)
        if extras:
            methods[f"pv{var}_main"] = c.main
            methods[f"pv{var}_pack_fit"] = lambda c=c: c.prepare(f.q8)
            if 465 <= var <= 477 and 465 in objects:
                eq = [torch.equal(a, b) for a, b in zip(objects[465].prepared, c.prepared, strict=True)]
                report[var]["staged_equal"] = eq
                assert all(eq), (var, eq)
    methods["fit"] = lambda: fit(f.val, f.table, c.variant, f.keys)
    methods["fit_pack"] = lambda: c.prepare(f.q8)[2:]
    timing, _ = paired(methods, burst=2, rounds=rounds)
    print("timings", f.layer, f.keys, tail, f.dtype, timing["median_us"], flush=True)
    return dict(variants=report, **timing)


def repeatability(c):
    """Stop before timing if repeated calls do not agree. No inputs saved."""
    baseline = c(False).clone()
    full = c().clone()
    rows = []
    def compare(tag,x,y):
        diff = (x!=y).reshape(8192,32,128)
        mask = diff.any(-1)
        d = (x.float()-y.float()).nan_to_num()
        rows.append(dict(phase=tag, unequal=int(diff.sum()), by_group=mask.sum(0).tolist(),
                         parity=mask.reshape(-1,2,128,32).sum((0,2,3)).tolist(),
                         columns=diff.sum((0,1)).tolist(),
                         nonfinite=int((~torch.isfinite(x)).sum()),
                         l2=distance(x.nan_to_num(),y.nan_to_num()), peak=float(d.abs().max())))
    compare("full-ready",full,baseline)
    for r in range(3):
        c.out.fill_(float("nan"))
        compare("repeated-ready",c(False),baseline)
        c.out.fill_(float("nan"))
        compare("repeated-full",c(),full)
    print("repeat", c.variant, [(a["phase"],a["unequal"],round(a["l2"],6)) for a in rows],flush=True)
    return rows


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repeatability",action="store_true")
    p.add_argument("--variants", nargs="+", type=int, default=[130, 131, 132, 133, 134, 135])
    p.add_argument(
        "--tail",
        type=int,
        default=256,
        help="-1 BW, -2 BW wide, 0 T150, positive multiple of 128 for fixed",
    )
    p.add_argument(
        "--check-frozen", action="store_true", help="Also match the frozen FP16-PV arm to its own reference"
    )
    p.add_argument("--all-first-layers", action="store_true")
    p.add_argument("--layers", type=int, nargs="+", default=[47])
    p.add_argument("--keys", type=int, nargs="+", default=[32768])
    p.add_argument("--dtypes", choices=["bf16", "fp16"], nargs="+", default=["fp16"])
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--extras", action="store_true")
    p.add_argument("--code-probe", action="store_true", help="Test byte conversions separately on the B223 image")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--no-timing", action="store_true")
    a = p.parse_args()
    if a.check_frozen and not a.verify:
        p.error("--check-frozen requires --verify")
    if 8192 in a.keys:
        from pv_stage import FRONT

        if a.tail != 256 or any(v not in FRONT for v in a.variants):
            raise ValueError("First-chunk replay requires a causal leading prefix and a 256-token tail")
    if any(v >= 9000 or v in (243, 244, 397, 398, 559, 560, 685, 686, 786, 787) for v in a.variants):
        raise ValueError("Diagnostics are never inference candidates")
    if a.verify and set(a.variants) & {859, 867}:
        raise ValueError("Unsafe first-MMAC schedules failed ready/full equivalence")
    if a.verify and set(a.variants) & set(range(559, 569)):
        raise ValueError("Clock probes and unverified exponent variants")
    if a.verify and set(a.variants) & (set(range(494, 558)) - {543, 547, 551, 555}):
        raise ValueError(
            "Numerical probes only. Use the guarded production implementation for verification."
        )
    if a.verify and set(a.variants) & {149, 150, 155, 156, 158, 159, 172, 173, 174, 184, 185, 186}:
        raise ValueError("Ablations are not eligible for verification")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    assert torch.cuda.device_count() == 1
    native = Native()
    if a.code_probe:
        from p_code_probe import run
        run(native)
    report = dict(args=vars(a), binary=native.digest, stage=native.source, verified=False, tests=[])
    path = Path("op.json")
    for n in a.keys:
        for layer in range(48) if n == 8192 and a.all_first_layers else a.layers:
            tail = width(a.tail, layer, n)
            if not tail:
                continue
            for t in a.dtypes:
                dt = torch.float16 if t == "fp16" else torch.bfloat16
                f = Fixture(layer, n, dt, vendor=not a.no_timing)
                test = dict(layer=layer, keys=n, tail=tail, dtype=t, cache=f.cache_check)
                if a.repeatability:
                    assert a.no_timing and not a.verify and n==32768
                    test["repeat"]={str(v):repeatability(Candidate(f,native,tail,v)) for v in a.variants}
                if not a.no_timing:
                    test["time"] = screen(f, native, a.variants, tail, a.rounds, a.extras)
                report["tests"].append(test)
                path.write_text(json.dumps(report, indent=2) + "\n")
                if a.verify:
                    if "time" in test:
                        assert all("rejected" not in m for m in test["time"]["variants"].values())
                    from pv_ref import check

                    if n == 8192:
                        from pv_ref import check_124
                        from risk import first_layers

                        if any(layer not in first_layers(v) for v in a.variants):
                            test["frozen124_l2"] = check_124(f)
                    if a.check_frozen:
                        from pv_ref import check_frozen

                        test["frozen_reference"] = dict(variant=f.control_var, same_l2=check_frozen(f))
                    test["accuracy"] = {}
                    for var in a.variants:
                        c = Candidate(f, native, tail, var)
                        stats = check(f, c)
                        print(layer, n, t, var, stats, flush=True)
                        test["accuracy"][var] = stats
                        path.write_text(json.dumps(report, indent=2) + "\n")
                        del c
                del f
    assert report["tests"]
    report["verified"] = a.verify and all(
        item["same_l2"] < 0.01 and item["missing_l2"] < 0.01 and item["elements"] == 33554432
        for case in report["tests"]
        for item in case["accuracy"].values()
    )
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
