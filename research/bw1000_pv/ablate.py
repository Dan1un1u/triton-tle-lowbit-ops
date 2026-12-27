"""Non-numerical graph bounds. None of these timings is a solution latency."""

import argparse
import json
from pathlib import Path

import torch
from bench_five import capture, paired
from operator_base import Fixture
from pv_op import Candidate
from pv_stage import Native

LABELS = (
    "control",
    "no_token_scale",
    "no_peak",
    "no_mass",
    "constant_pack_gain",
    "no_exp",
    "quarter_qk",
    "quarter_pv_and_pack",
    "no_peak_or_mass",
    "no_scale_exp_peak_mass",
    "quarter_qk_no_scale",
    "quarter_dots",
)


FOLLOWUP = {
    1119: "control",
    9101: "fixed_peak",
    9102: "one_mass",
    9103: "fixed_pack_gain",
    9104: "bytes_without_rounding",
    9105: "word_without_packing",
    9106: "raw_pv_partial",
    9107: "quarter_pv_and_pack",
    9108: "abs_instead_of_exp",
    9109: "fixed_peak_and_word",
    9110: "quarter_qk",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=int, choices=(9000, 1119), default=9000)
    args = parser.parse_args()
    torch.set_num_threads(4)
    f = Fixture(47, 32768, torch.float16, vendor=False)
    native = Native()
    base = Candidate(f, native, 256, args.base)
    methods, nonfinite, rejected = {}, {}, []
    cases = FOLLOWUP if args.base == 1119 else dict(enumerate(LABELS, start=9000))
    for i, name in cases.items():

        def tap(i=i):
            y = native.launch(f.geometry, base.prepared, base.out, base.flags, 256, i)
            # A removed mass term can make a diagnostic quotient NaN. Check
            # all bits, including NaN payloads, rather than comparing NaN
            # values or disabling checks on graph replay.
            return y.view(torch.int16) if args.base == 1119 else y

        if args.base == 1119:
            bad = int((~torch.isfinite(tap().view(torch.float16))).sum())
            print(name, "diagnostic_nonfinite", bad, flush=True)
            nonfinite[name] = bad
            if i == 1119:
                assert bad == 0 and not int(base.flags.sum())
            try:
                graph, raw = capture(tap)
                bits = raw.clone()
                for _ in range(4):
                    graph.replay()
                    if not torch.equal(bits, raw):
                        raise RuntimeError("Graph outputs differ from the pre-capture check")
            except RuntimeError as exc:
                if i == 1119 or str(exc) != "Graph outputs differ from the pre-capture check":
                    raise
                print("Rejected unstable perturbation", name, flush=True)
                rejected.append(name)
                continue
        methods[name] = tap
    timing, _ = paired(methods, burst=2, rounds=11)
    print(timing["median_us"], flush=True)
    result = dict(base=args.base, cases=cases, binary=native.digest, not_for_inference=True, scope="main kernel only", timing=timing)
    result["nonfinite"] = nonfinite
    result["rejected"] = rejected
    Path("ablate.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
