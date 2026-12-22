"""Offline audit of the redacted summaries; inference and raw data are not needed."""

import argparse
import json
from hashlib import sha256
from math import isclose, isfinite
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = "92dcef4273f5891e"


def verify_release(pack):
    """Recompute both kinds of speedups. Always use this run's same-board reference."""
    bf = pack["bf16"]
    assert len(bf["labels"]) >= 1 and len(set(bf["labels"])) == len(bf["labels"])
    assert bf["n_fixed"] == 12 * len(bf["labels"])
    assert bf["n_free"] == 6 * len(bf["labels"])
    assert len(set(pack["sources"].values())) == len(pack["sources"])
    seen = set()
    for group, plan in pack["groups"].items():
        encoded = json.dumps(plan["config"], sort_keys=True).encode()
        assert sha256(encoded).hexdigest()[:16] == group
        assert not seen.intersection(plan["labels"])
        seen.update(plan["labels"])
        for label in plan["labels"]:
            row = pack["runs"][label]
            assert row["signature"] == group
            assert sum(row["route"].values()) == 144
        for kind, ref, n in (("fixed", "fixed", 24), ("natural", "free", 6)):
            if kind not in plan:
                assert kind == "natural"
                continue
            z = plan[kind]
            assert z["n"] == len(plan["labels"]) * n
            assert len(z["times_ms"]) == len(z["speed_vs_bf16"]) == len(bf[ref]) == 3
            for a, b, ratio in zip(bf[ref], z["times_ms"], z["speed_vs_bf16"]):
                assert all(t > 0 and isfinite(t) for t in (a, b, ratio))
                assert isclose(a / b, ratio, abs_tol=1e-10)
            assert isclose(
                z["headroom_ms"], bf[ref][-1] / 1.5 - z["times_ms"][-1], abs_tol=1e-8
            )
    assert seen == set(pack["runs"])


def check_tail(panel, cfg):
    """Tie the isolated kernel, two rank inputs and deployed runtime together."""
    target = [k for k in panel if k["tag"] == "wide32"]
    assert len(target) == 1
    case = target[0]
    assert case["context"] == 32768 and not case["diagnostic_only"]
    assert set(case["ranks"]) == {"0", "1"}
    rates = []
    for run in case["ranks"].values():
        arms = run["arms"]
        direct = arms["wide+r7+den+center+native+prefix"]
        assert set(cfg["variants"]) == {"16384", "24576", "32768"}
        for pair in cfg["variants"].values():
            assert pair == [direct["binary"], "r7+den+center+native+prefix"]
        checks = direct["checks"]
        assert set(checks) == {"normal", "boundary", "stress"}
        assert all(
            row["fallback_exact"]
            and row["flag_diff"] == 0
            and 0 <= row["l2"] < 0.01
            and row["reference"] == "f16"
            for row in checks.values()
        )
        assert checks["stress"]["rejected"] > 0
        rates.append(arms["cann"]["full_ms"] / direct["full_ms"])
    return rates


def check_l2(numeric, cfg):
    total = 0
    for key in ("qaMixA", "qaWide3", "qa3write", "pjwitness"):
        entry = numeric["operator"][key]
        assert entry["changed_masks"] == 0
        pack = entry["all"]
        assert pack["n"] == 288 and not pack["changed_pairs"]
        for ref in ("torch", "c8"):
            stats = pack[ref]
            assert 0 <= stats["pooled"] <= stats["worst"] < 0.01
            assert not stats["above_or_equal_1pct"]
        total += pack["n"]
    writers = numeric["writers"]
    assert writers["prefill_checked"] == [48, 48]
    assert sorted((t["rank"], t["checked"]) for t in writers["compared"]) == [
        (i, 127 * 48 * 512) for i in range(2)
    ]
    assert writers["token"]["binary"] == cfg["token"]
    assert writers["value"]["binary"] == cfg["value"]
    print("CPU reference tensors:", total)


def verify(directory):
    def get(name):
        return json.loads((directory / (name + ".json")).read_bytes())

    release = get("release6")
    verify_release(release)
    assert release["board"] == 6 and release["bf16"]["labels"] == ["before", "after"]
    primary = release["groups"][PLAN]
    cfg = primary["config"]
    assert cfg["calibration"] == "static" and cfg["fp16"]
    assert cfg["layers"] == [0, 1, 42, 43, 44, 45, 46, 47] and cfg["orbit"] == [
        15,
        32,
        34,
        36,
    ]
    assert cfg["slots"] and cfg["value"] and cfg["token"]
    for label in primary["labels"]:
        assert release["runs"][label]["route"] == {
            "control16": 24,
            "mix16": 108,
            "pv16": 12,
        }
    print("32K final chunk, CANN FP16 / candidate:", check_tail(get("panel"), cfg))
    checks = get("controlAudit")
    gate = checks["controls"]
    assert len(gate) == 8
    assert {z["board"] for z in gate.values()} == {3, 6, 7}
    for attempt in checks["aborted"]:
        assert not attempt["completed"] and attempt["measured"] == 0
        assert attempt["failures"] and all(
            max(result["legacy"], result["exact"]) >= 0.01
            or result["preactivation"] >= 0.001
            for result in attempt["failures"]
        )
    sources = set()

    for name in (
        "release6",
        "verify3",
        "crossCert",
        "io3cert",
        "pjtiming",
        "board7cert",
        "rep7",
        "changes6",
        "progress6",
    ):
        pack = get(name)
        verify_release(pack)
        assert pack["model"] == release["model"]
        if PLAN in pack["groups"]:
            group = pack["groups"][PLAN]
            assert cfg == group["config"]
            for label in group["labels"]:
                key = pack["sources"][label]
                assert (
                    gate[key]["board"] == pack["board"]
                    and gate[key]["signature"] == PLAN
                )
                arms = gate[key]["arms"]
                assert set(arms) == {"guard", "orbit8", "inner16", "frozen"}
                for trial in arms.values():
                    assert max(trial.values()) < 0.01 and trial["preactivation"] < 0.001
                sources.add(key)
            print(
                name,
                "board",
                pack["board"],
                "fixed",
                group["fixed"]["speed_vs_bf16"],
                "natural",
                group["natural"]["speed_vs_bf16"],
            )
    assert sources == set(gate)
    print(
        "Pinned gate preflights",
        len(sources),
        "aborted control diagnostics",
        len(checks["aborted"]),
    )
    check_l2(get("numericAll"), cfg)
    extra = get("extraShadow")
    assert extra["config"] == cfg
    assert extra["documents"] == 432 and extra["tensors"] == 432 * 288
    assert not extra["all"]["matched_pv"]["at_or_above_1pct"]
    print(
        "Matched floating PV on two held-out ledgers, worst L2:",
        extra["all"]["matched_pv"]["worst"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--path", type=Path, default=HERE / "evidence")
    verify(cli.parse_args().path)
