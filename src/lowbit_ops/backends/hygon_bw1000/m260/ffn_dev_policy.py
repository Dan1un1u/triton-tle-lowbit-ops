"""Opt-in M260 memory-policy experiments. Keep the arithmetic and control ISA fixed.

The launcher verifies the lab report, all overlay hashes and the device before
installing the measured image. Never infer a serving hash from the image on disk.
"""
from hashlib import sha256
import json
import re

from ffn_hcu_hints import MODES


def require(ok, message):
    if not ok:
        raise ValueError(message)


if not __debug__:
    raise RuntimeError("M260 proof checks require Python assertions")

# write_s remains the historical control even inside a development workspace.
POLICIES = set(MODES) - {"write_s"}
require(not POLICIES.intersection({"both4", "publish8", "twin", "delay4", "only64", "offset5"}),
        "development policy shadows a frozen recipe")


def policy_schedule(operation, key, schedule, frozen_digest):
    """Only the selected memory modifier and its application sites can change."""
    target, flag = MODES[key]
    gate = operation == "gate"
    sites = {"store": 5 if gate else 16, "x": 4 if gate else 12, "w": 8 if gate else 24}
    require(target in sites and flag in ("glc", "slc", "glc slc"), "invalid memory policy")
    actual = (schedule["modifies"], schedule["cache_policy"], schedule["sites"])
    require(actual == (target, flag, sites[target]), "unexpected memory-policy sites")
    reference = dict(schedule, modifies="store", cache_policy="slc", sites=sites["store"])
    if gate:
        require(schedule["gate_recipe"] == key, "wrong Gate recipe")
        reference["gate_recipe"] = "write_s"
    payload = json.dumps(reference, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(sha256(payload.encode()).hexdigest() == frozen_digest,
            "unexpected change outside the memory policy")


def verify_report(report):
    """Called both after the four real lab replays and on the host before serving."""
    checks = {"gate": "p_issue", "down": "p_duet"}
    for op, arm in checks.items():
        proof = report.get(op + "_issue")
        if not proof:
            continue
        key = proof["schedule"].get("gate_recipe") if op == "gate" else proof["key"]
        if key not in POLICIES:
            continue
        require(report["verified"] and re.fullmatch("[0-9a-f]{40}", report["study"])
                and proof["candidate_source"] == report["study"], "stale candidate proof")
        require(re.fullmatch("[0-9a-f]{64}", proof["code"]) and proof["code"] != proof["input_code"],
                "missing or unchanged candidate ISA")
        require({t["site"] for t in report["tests"]} == {0, 60, 120, 191}, "incomplete routing sites")
        for t in report["tests"]:
            result = t["checks"][arm]
            require(t["timed_output_exact"] and result["exact"] and result["ok"]
                    and 0 <= result["output_l2"] < .01, "M260 replay or L2 check failed")


def check_image(plan, operation, key, expected, actual):
    """Frozen recipes pin .text in source. New ones pin it in the verified proof."""
    if key not in POLICIES:
        require(expected is not None and actual == expected, "frozen " + operation + " ISA mismatch")
        return {}
    require(expected is None, "unexpected frozen hash for development policy")
    source = plan["study"]["source"]
    require(re.fullmatch("[0-9a-f]{40}", source), "missing candidate source")
    if plan["task"] != "lab":
        selected = plan[operation + "_issue"]
        require(selected["candidate_source"] == source and selected["code"] == actual,
                "candidate differs from its lab proof")
    return {"candidate_source": source}
