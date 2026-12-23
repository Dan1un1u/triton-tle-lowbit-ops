"""Keep the FP32 accumulator and the fallback. Measure a conservative larger range.

For a positive finite row mass the only new path is log(mass) in (52,68].
All other decisions and all previous in-range math must remain bit-identical.
The 64-page numerator bound uses FP16 handoff, exp(68), 512/127 and the
observed V scale cap. Explicit checks are also required for the new boundary.
"""

from pathlib import Path
import argparse
import json
import math

from variants import change, CUBE, VEC, HEAD

BASE = "r7+den+center+native+prefix"
LIMIT = "limit68"
OLD_KERNEL = "12ce9d19b85559353999bbe501f944e400172d923ebac164893b4d899696dba1"
NEW_KERNEL = "f62af85033c741b9819c0de4fba492ef1813218829ace52d7b663c4d67ba3414"
DIRECT_LIMIT = "6549fa745f1e0654"
# Exclude the timing file digest, while retaining the exact chosen route.
ORDERED_LIMIT = "3f2f7b1763341728"
ORDERED_LIMIT9 = "1c4576691c6c9596"


def ordered_tag(config):
    from risk_map import BASE as FOUR, TAIL9

    assert "reduction" in config
    if config["orbit"] == FOUR:
        return ORDERED_LIMIT
    assert config["orbit"] == TAIL9
    return ORDERED_LIMIT9


def prior_signature(config, spec):
    # A different tag or a different vdiv implementation should fail the
    # independent gate controls. Only normalize this exact object substitution.
    from hashlib import sha256
    from quality_matrix import policy

    assert not spec["paired"] and spec["legacy"] == dict(
        sha=OLD_KERNEL, binary="mixPrev16", limit=52
    )
    assert spec["wide"] == dict(sha=NEW_KERNEL, binary="mix16", limit=68)
    assert len(set(spec["evidence"])) == 3
    assert all(len(x) == 64 for x in spec["evidence"])
    assert sha256(json.dumps(policy(config), sort_keys=True).encode()).hexdigest()[:16] == (
        ordered_tag(config) if "reduction" in config else DIRECT_LIMIT
    )
    variants = {str(c): [NEW_KERNEL, BASE] for c in (16384, 24576, 32768)}
    assert config["variants"] == variants
    return dict(config, variants={c: [OLD_KERNEL, BASE] for c in variants})


def patch(x):
    assert math.exp(68) * 64 * 65504 * 512 / 127 * 16 < 3.4e38
    assert math.exp(68) * 127 < 3.4e38
    assert "vcmpvs_le(bits + BlockBytes, compact, static_cast<float>(MaxMass)" in x
    assert "vcmpvs_ge(bits, compact, static_cast<float>(MinMass)" in x
    x = change(
        x,
        "// Match the original e^-40 and e^52 guard in the new denominator units.",
        "// Retain e^-40. Extend the finite FP32 denominator range to e^68.",
    )
    return change(x, "3.831008000716577e22f", f"{math.exp(68):.16e}f")


HOOK = """
                if name=="var0":
                    previous=(flags.clone(),result.clone())
                if name=="var1":
                    old,control=previous
                    prev_ok=old.all(1)
                    # New safety limit may recover a tile. No new rejection or
                    # change in any pre-existing successful output is allowed.
                    assert not (flags.logical_not()&old).any()
                    different=prev_ok & fail.logical_not()
                    kept=different.view(8,128).T.repeat_interleave(64,0).repeat_interleave(2,1)
                    restored=~prev_ok & ~fail
                    new_rows=restored.view(8,128).T.repeat_interleave(64,0).repeat_interleave(2,1)
                    assert result[kept].view(torch.uint8).equal(control[kept].view(torch.uint8))
                    assert result[rows].view(torch.uint8).equal(control[rows].view(torch.uint8))
                    details[name]["range"]={
                        "accepted_before":int(prev_ok.sum()),"recovered":int(restored.sum()),
                        "retained_fallback":int(fail.sum()),"unchanged_bits":True,
                        "new_only":err(result[new_rows],control[new_rows]) if restored.any() else None}
"""


def install_sweep(run, path, *, compare_limits=True):
    run.replace(
        path,
        '["normal", "stress", "boundary"]',
        '["normal", "stress", "boundary", "limit_near"]',
    )
    run.replace(
        path,
        "def guard_rows(q, codes, scales, kc):",
        "def guard_rows(q, codes, scales, kc, shift=0.):",
    )
    run.replace(path, "53.0, 54.0]).repeat(16)", "53.0, 54.0]).repeat(16) + shift")
    run.replace(path, "high = 55.0 / x.amax(1)", "high = (55.0 + shift) / x.amax(1)")
    key = '            if case == "boundary":'
    run.replace(
        path,
        key,
        """            if case == "limit_near":
                probe[:, 3].copy_(guard_rows(q,codes,scale,kc,16.0))
"""
        + key,
    )
    key = '                print("CHECK", rank, name, case, details[name], flush=True)'
    if compare_limits:
        run.replace(path, key, HOOK + key)
    compile(path.read_text(), str(path), "exec")


def verify(folder):
    from panel import digest, REPLAY, paired

    path = folder / REPLAY
    record = json.loads((path / "report.json").read_bytes())
    cfg = record["config"]
    assert (
        record["completed"]
        and cfg["export"]
        and cfg["guard_test"]
        and not cfg["cost_probes"]
    )
    assert cfg["device_source"] == digest(path / "input/sweep_device.py")
    ctx = cfg["standalone_context"]
    base = ("wide+" if ctx > 16384 else "") + BASE
    v = cfg["variants"]
    assert {k: j["name"] for k, j in v.items()} == {
        "var0": base,
        "var1": base + "+" + LIMIT,
    }
    places = []
    for k in ("var0", "var1"):
        parent = folder.parent / v[k]["root"] / "c8-paged-int8-pv-build-v12"
        assert parent.parent.parent == folder.parent
        assert (
            digest(parent / "paged-int8-pv.o")
            == digest(path / "input" / (k + ".o"))
            == v[k]["sha"]
            == record["sha256"][k]
        )
        places.append(parent)
    for obj in (
        "paged-int8-pv.mlir",
        "input/" + CUBE,
        "input/" + HEAD,
        "input/c8_band_pv_cube.cce",
    ):
        assert digest(places[0] / obj) == digest(places[1] / obj)
    assert (
        patch((places[0] / "input" / VEC).read_text())
        == (places[1] / "input" / VEC).read_text()
    )
    result = dict(
        board=cfg["board"],
        context=ctx,
        source=digest(path / "report.json"),
        original=v["var0"]["sha"],
        candidate=v["var1"]["sha"],
        ranks={},
    )
    assert set(record["ranks"]) == {"0", "1"}
    for rank, r in record["ranks"].items():
        assert r["stats"]["var1"]["repeat"] and r["stats"]["var0"]["repeat"]
        obs = result["ranks"][rank] = dict(
            timing=paired(r["times"]["var0"], r["times"]["var1"]), cases={}
        )
        for case in ("normal", "stress", "boundary", "limit_near"):
            cur = r[case]["var1"]
            ctl = r[case]["var0"]
            info = cur["range"]
            assert cur["reference"] == ctl["reference"] == "f16"
            assert cur["rejection_exact"] and info["unchanged_bits"]
            assert (
                info["accepted_before"] + info["recovered"] + info["retained_fallback"]
                == 1024
            )
            assert info["retained_fallback"] == cur["rejects"]
            assert info["recovered"] == ctl["rejects"] - cur["rejects"]
            if not info["recovered"]:
                assert cur["bits"] == ctl["bits"]
            obs["cases"][case] = dict(
                **info,
                old_l2=ctl["error"]["l2"],
                new_l2=cur["error"]["l2"],
                old_mask=ctl["mask_bits"],
                new_mask=cur["mask_bits"],
            )
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("panels", type=Path, nargs="+")
    a.add_argument("--save", required=True, type=Path)
    opt = a.parse_args()
    out = [verify(p.resolve(strict=True)) for p in opt.panels]
    with opt.save.open("x") as w:
        print(json.dumps(out, allow_nan=False, indent=2), file=w)
