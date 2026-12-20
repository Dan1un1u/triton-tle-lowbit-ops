"""Measure V saturation and calibration on the same 96 samples as score_path.

One *separate* development request is used for all scales. No answer, prompt
text, evaluation statistic or current query enters the scale computation.
The only consumers of the generated script are offline CPU control runs.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil

from prefix_control import BASE, Path, transform
from threshold_variant import one

DEVELOPMENT = "e1cfcec05f90a2eafb81c0156ae49d33ccaeef66d4fc77e423a6072613a653dd"

CAL = """
    development = Path("/devcase")
    proof = json.loads(Path("/devref.json").read_bytes())
    assert proof["config"]["capture"] == "e1cfcec05f90a2eafb81c0156ae49d33ccaeef66d4fc77e423a6072613a653dd"
    assert hashlib.sha256((development / "c8-result.json").read_bytes()).hexdigest() == proof["config"]["capture"]
    row = next(r for r in proof["records"] if (r["rank"], r["layer"]) == (rank, layer))
    supplied = load(development / f"pv-r{rank}" / f"value-{layer}.pt")
    assert raw_v.shape == supplied.shape == (32768, 2, 128)
    assert finger(supplied) == row["qkv"][2] != record["qkv"][2]
    old_scale = load(development / f"pv-r{rank}" / f"cache-{layer}.pt")["sv"]
    assert finger(old_scale) == row["qkv"][4]
    assert finger(cache["sv"]) == record["qkv"][4]
    baseline = cache["sv"].reshape(2, 128)
    scale = (supplied.abs().amax(0).float() / 127).bfloat16()
    proposed = torch.maximum(baseline, scale)
    n = int((proposed > baseline).sum())
    spec = {"dev": row["qkv"][2], "before": finger(baseline), "after": finger(proposed),
            "raised": n, "init": int((scale > baseline*2).sum()),
            "different": int((old_scale.reshape_as(baseline) != baseline).sum()),
            "dev_baseline": row["qkv"][4]}
    stats = {}
"""

OPTIONS = """
        prefix = {}
        for key, value in [
                ("dev", scale[g]),
                ("joint", proposed[g]),
                ("limit2", torch.minimum(proposed[g], baseline[g]*2)),
                ("old2", baseline[g]*2),
            ]:
            candidate = value.float()
            assert bool((candidate > 0).all())
            codes = (v0 / candidate).round()
            stats[key] = stats.get(key, 0) + int((codes.abs() > 127).sum())
            prefix[key] = (codes.clamp(-127, 127) * candidate).bfloat16().float()
"""


def updated():
    t = transform((BASE / "score_path.py").read_bytes()).decode("utf8")
    t = one(t, "    clipped_prefix = dict.fromkeys((2, 16, 128), 0)\n    new_clip = dict.fromkeys((2, 4), 0)", CAL)
    t = t[:t.index("        prefix = {}")] + OPTIONS + t[t.index("        for h in range(g * 8, (g + 1) * 8):"):]
    t = one(t, "prefix=clipped_prefix, wide=new_clip", "adjustments=spec, saturation=stats")
    compile(t, "value_probe.py", "exec")
    return t.encode("utf8")


def stage(dest):
    result = updated()
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    for p in ("contract.py", "full_reference.py"):
        shutil.copyfile(BASE / p, dest / p)
    (dest / "value_probe.py").write_bytes(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    stage(parser.parse_args().dest)
