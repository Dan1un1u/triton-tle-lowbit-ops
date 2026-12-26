"""Non-numerical graph bounds. None of these timings is a solution latency."""

import json
from pathlib import Path

import torch
from bench_five import paired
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


def main():
    torch.set_num_threads(4)
    f = Fixture(47, 32768, torch.float16, vendor=False)
    native = Native()
    base = Candidate(f, native, 256, 9000)
    methods = {}
    for i, name in enumerate(LABELS):

        def tap(i=i):
            return native.launch(f.geometry, base.prepared, base.out, base.flags, 256, 9000 + i)

        methods[name] = tap
    timing, _ = paired(methods, burst=2, rounds=11)
    print(timing["median_us"], flush=True)
    result = dict(binary=native.digest, not_for_inference=True, scope="main kernel only", timing=timing)
    Path("ablate.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
