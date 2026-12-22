"""Isolate Vector phases using route B's intrusive clock probes.

The instrumented programs stay in a separate replay with 'cost_probes' set.
Do not use serialized ticks to estimate whole-request latency.
"""

import argparse
import json
from pathlib import Path
import shutil
import statistics
import subprocess

import screen
from screen import run, variants

SHORT = "qfour+r7+den+center+native+prefix"
WIDE = "wide+r7+den+center+native+prefix"
MARK = "+clock"
LABELS = (
    "load",
    "unpack",
    "mask",
    "max",
    "coeff",
    "affine",
    "exp",
    "sum1",
    "phase",
    "sum2",
    "encode_issue",
    "mass_cast",
    "mass_update",
    "previous_pv",
    "empty",
)
HOOK = """
        if name in CFG['clock_pairs']:
            baseline=CFG['clock_pairs'][name]
            assert torch.equal(verified[baseline],verified[name]), (name,baseline,"changed output")
            assert torch.equal(mask_by_name[baseline],flags), (name,baseline,"changed guard")
            area=shared.links[name].workspace[22*1024**2:][:24*2*64*512]
            raw=area.cpu().view(torch.int32).view(24,2,64,16,8)[:,:,:49]
            assert (raw==raw[...,:1]).all()
            ticks=raw[...,0].long() & 0xffffffff
            ticks=(ticks-ticks[...,:1])&0xffffffff
            durations=ticks.diff(dim=-1)[:,:,4:-1,:].reshape(-1,15)
            assert int(durations.min())>=0 and int(ticks.max())<2**31
            print("TICKS_COVERAGE",rank,name,int((durations.sum(1)>0).sum()),int(durations[:,-1].min()),float(durations[:,-1].float().median()),flush=True)
            # Adjacent clock reads can fall within the same tick. Validate
            # every real compute interval as a group, ignoring the empty pair.
            assert (durations[:,:-1].sum(1)>0).all()
            record.setdefault("clock_samples",{})[name]=dict(
                same_bits=True,same_mask=True,durations=durations.tolist())
        mask_by_name[name]=flags.clone()
"""


def probe(anchor, name):
    root = screen.folder(anchor)
    build = root / run.BUILD
    src = build / "input"
    shutil.copytree(anchor / run.BUILD / "input", src)
    variants.apply(src, name[: -len(MARK)])
    # The balanced schedule permutes launch ids. Six logical tiles x four
    # head pairs can visit the same physical core twice, so address samples
    # by the unique logical pair, never by the executing core id.
    run.replace(
        src / variants.VEC,
        "dst + ((core * 2 + sub) * 64 + band) * 128,",
        "dst + (((tile * 4 + head_pair) * 2 + sub) * 64 + band) * 128,",
    )
    (src / "timing").touch(exist_ok=False)
    subprocess.run(["bash", str(src / run.SCRIPT), str(root), str(build)], check=True)
    assert (build / "timing-enabled").is_file()
    (build / "driver.status").write_text("0\n")
    return build / "paged-int8-pv.o"


def setup(opt):
    # Compare each measurement program to its own normal binary in the same replay.
    opt.names = [SHORT, WIDE, "orbit" + MARK, SHORT + MARK, WIDE + MARK]
    opt.rounds = 3
    opt.fast = opt.profile = opt.pipe_graph = opt.vendor = opt.ready = opt.export = (
        False
    )
    opt.cost_probes = True
    builder = screen.binary

    def stage(anchor, name):
        return probe(anchor, name) if name.endswith(MARK) else builder(anchor, name)

    screen.binary = stage
    try:
        root = screen.prepare(opt)
    finally:
        screen.binary = builder
    stage = root / run.REPLAY / "input"
    desc = stage / "sweep.json"
    cfg = json.loads(desc.read_bytes())
    assert cfg["wide_variants"] == ["var1", "var4"] and not cfg["diagnose"]
    cfg["clock_pairs"] = dict(var2="pv8", var3="var0", var4="var1")
    cfg["cost_probes"] = True
    p = stage / "sweep_device.py"
    run.replace(
        p,
        '            if CFG.get("diagnose"):',
        '            if name in CFG["clock_pairs"]:',
    )
    run.replace(
        p,
        '    for name in bins:\n        if name == "deep":',
        '    mask_by_name={}\n    for name in bins:\n        if name == "deep":',
    )
    key = "        verified[name] = outputs[name].cpu()"
    run.replace(p, key, key + HOOK)
    compile(p.read_text(), str(p), "exec")
    cfg["device_source"] = run.digest(p)
    desc.write_text(json.dumps(cfg))
    return root


def summary(sample):
    rows = sample["durations"]
    assert len(rows) == 24 * 2 * 44 and sample["same_bits"] and sample["same_mask"]
    assert all(len(row) == 15 and min(row) >= 0 and sum(row[:-1]) > 0 for row in rows)
    elapsed = [statistics.median(x) for x in zip(*rows)]
    return dict(
        n=len(rows),
        empty_zero=sum(not row[-1] for row in rows),
        bitwise=True,
        flags=True,
        raw_median=dict(zip(LABELS, elapsed)),
        adjusted={n: max(0, t - elapsed[-1]) for n, t in zip(LABELS, elapsed)},
    )


def audit(path):
    doc = json.loads(path.read_bytes())
    cfg = doc["config"]
    assert doc["completed"] and cfg["cost_probes"] and set(doc["ranks"]) == {"0", "1"}
    pairs = cfg["clock_pairs"]
    assert pairs == dict(var2="pv8", var3="var0", var4="var1")
    normal = {k: doc["sha256"][v] for k, v in pairs.items()}
    timed = {k: doc["sha256"][k] for k in pairs}
    assert len(set(normal.values()) | set(timed.values())) == 6
    labels = dict(var2="orbit", var3="narrow", var4="wide")
    report = dict(
        board=cfg["board"],
        diagnostic_only=True,
        source=run.digest(path),
        ranks={},
        programs={},
    )
    for k, v in labels.items():
        report["programs"][v] = dict(regular=normal[k], clock=timed[k])
    for rank, data in doc["ranks"].items():
        assert set(data["clock_samples"]) == set(pairs)
        report["ranks"][rank] = {
            labels[k]: summary(s) for k, s in data["clock_samples"].items()
        }
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("anchor", type=Path)
    ap.add_argument("--board", required=True, type=int)
    ap.add_argument("--wide-source", type=Path, required=True)
    ap.add_argument("--edge-pack", type=Path, required=True)
    ap.add_argument("--save", type=Path, required=True)
    opts = ap.parse_args()
    root = setup(opts)
    print("STAGED", root, flush=True)
    screen.run_job(root)
    report = audit(root / run.REPLAY / "report.json")
    opts.save.write_text(
        json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )
