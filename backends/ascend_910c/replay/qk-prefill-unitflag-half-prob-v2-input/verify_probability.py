"""Compare rounded per-row probabilities on the same four page pairs."""
import argparse
from functools import partial
import json
from pathlib import Path

import torch
import verify_k_scale as fixture

ROOT = Path("/result")
ARMS = ("unitflag", "half_mul", "half_exp")
OBJECTS = {"unitflag": Path("/unit/unitflag.o"),
           "half_mul": ROOT / "half_mul.o", "half_exp": ROOT / "half_exp.o"}
fixture.OBJECTS = OBJECTS
previous_reference = fixture.reference


def rounded_reference(data, table, folded, mode):
    assert folded
    scores, _, _, _ = previous_reference(data, table, folded)
    ids = table[0, :fixture.PAIRS * 2].long()
    present = (ids >= 0) & (ids < data["k"].shape[0])
    pages = torch.where(present, ids, 0)
    keys = data["k"][pages, 0].float().reshape(fixture.PAIRS * 256, 128)
    dots = data["q"].float() @ keys.T
    effective_scale = fixture.scale_bits(data["ks"][pages, 0].flatten()).view(torch.float32)
    narrow = (dots * effective_scale[None, :]).half()
    half_logit = narrow * (data["qs"] * (fixture.SCALE * 64)).half()[:, None]
    weight = half_logit.exp().float() if mode == "half_exp" else half_logit.float().exp()
    weight = weight.masked_fill(~present.repeat_interleave(fixture.PAGE)[None, :], 0)
    weight = weight.reshape(fixture.ROWS, fixture.PAIRS, 256)
    left, right = weight.split(fixture.PAGE, dim=-1)
    denominator = (left + right).sum(-1).sum(-1)
    probability = weight.bfloat16().float().clamp_max(2.0 ** 90)
    value = data["v"][0, 0, :fixture.PAIRS].float()
    numerator = (probability.transpose(0, 1) @ value).sum(0)
    return scores, probability.transpose(0, 1)[-2:], denominator, numerator


def native():
    outputs = {}
    for arm in ARMS:
        fixture.reference = previous_reference if arm == "unitflag" else partial(rounded_reference, mode=arm)
        outputs[arm] = {}
        for case in ("dense", "missing"):
            report = fixture.run(arm, case, check=True)
            scores = report["outputs"]["scores"]
            assert scores["exact"] == scores["elements"] == 65536, (arm, case, scores)
            outputs[arm][case] = report
    (ROOT / "half_prob_native.json").write_text(json.dumps(outputs, indent=2) + "\n")


def trace():
    report = {"native": json.loads((ROOT / "half_prob_native.json").read_text()), "simulation": {}}
    for arm in ARMS:
        binary_sha = fixture.digest(OBJECTS[arm])
        log = (ROOT / arm / "simulation.log").read_text()
        assert f"FLAGOS_K_SCALE_BINARY {arm} dense {binary_sha}" in log
        sections = fixture.summarize_trace(arm)
        report["simulation"][arm] = sections
        vector = sections["veccore0"]
        print("FLAGOS_HALF_PROB_SIM", arm, sum(vector["probability_window_us"]),
              sum(sections["cubecore0"]["wait_for_p_us"]), flush=True)
    report["lowering"] = {arm: json.loads((ROOT / f"{arm}_ir.json").read_text())
                          for arm in ("half_mul", "half_exp")}
    (ROOT / "half_prob_tile_report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("native", "replay", "trace"))
    parser.add_argument("arm", choices=ARMS, nargs="?")
    opts = parser.parse_args()
    if opts.action == "native":
        native()
    elif opts.action == "trace":
        trace()
    else:
        fixture.run(opts.arm, "dense", check=False)
