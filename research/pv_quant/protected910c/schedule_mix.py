"""Combine already screened changes without editing any original generator.

Every recipe starts at fast3, so that each extra tag corresponds to an
actual one-factor timing experiment. Recipes are explicit tuples in
schedule_recipes.py. Store only the selected tags alongside each result
to allow appending further independent candidates later.
"""

from hashlib import sha256
from pathlib import Path

import page_pipeline
import stripe_layout
import tile_order
import vector_issue
import vector_lanes
import vector_study
from schedule_recipes import CASES


def classify(names, ctx):
    layout = [k for k in names if k in stripe_layout.PLANS]
    assert len(layout) <= 1
    stripe = layout[0] if layout else None
    stripe_layout.validate(stripe, ctx)
    jobs = [k for k in names if k in tile_order.CASES]
    plans = [k for k in names if k in page_pipeline.CASES]
    lanes = [n for k in names if k in vector_lanes.CASES for n in vector_lanes.CASES[k]]
    issue = [k for k in names if k in vector_issue.CASES]
    known = (
        stripe_layout.PLANS.keys()
        | tile_order.CASES.keys()
        | page_pipeline.CASES.keys()
        | vector_lanes.CASES.keys()
        | vector_issue.CASES.keys()
    )
    assert names and set(names) <= known and len(names) == len(set(names))
    assert len(jobs) <= 1 and len(plans) <= 1
    assert len(lanes) == len(set(lanes))
    if jobs:
        assert tile_order.CASES[jobs[0]][0]
    if ctx == 16384 and set(issue).intersection(vector_issue.NARROW):
        raise ValueError(
            "A narrow-only shift cannot use the wide-score overlap buffers"
        )
    if "den" in lanes or "pack" in lanes:
        assert not any(k.startswith(("pack", "den")) for k in issue)
    if stripe:
        assert not any(k in lanes for k in ("den", "pack", "fold", "stride", "cross"))
        assert not any(k.startswith(("pack", "flatload", "col")) for k in issue)
    if "rows8" in lanes:
        assert "colaffine" not in issue
    return {
        "probes": list(names),
        "stripe": stripe,
        "lanes": lanes,
        "issue": issue,
        "schedule": jobs[0] if jobs else None,
        "pipeline": list(page_pipeline.CASES[plans[0]]) if plans else [],
    }


def register():
    cases = page_pipeline.register()
    for name, names in CASES.items():
        assert name.startswith("mix_") and name.isidentifier() and name.isascii()
        assert cases.setdefault(name, cases["fast3"]) == cases["fast3"]
        classify(names, 32768)
    return cases


def definitions(cfg):
    selected = {
        k: classify(CASES[k], cfg["standalone_context"])
        for k in cfg["vector_study"]
        if k in CASES
    }
    if not selected:
        return None
    signature = {
        Path(path).name: sha256(
            Path(path).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for path in (
            __file__,
            tile_order.__file__,
            stripe_layout.__file__,
            page_pipeline.__file__,
            vector_study.__file__,
            vector_lanes.__file__,
            vector_issue.__file__,
        )
    }
    return {"generators": signature, "anchor": "fast3", "cases": selected}


def verify(cfg):
    register()
    page_pipeline.verify(cfg)
    assert cfg.get("schedule_mix") == definitions(cfg)


def specialize(source, name):
    if name not in CASES:
        return
    # Wide-only placement safety is checked in definitions() before building.
    plan = classify(CASES[name], 32768)
    order = plan["schedule"]
    if order:
        tile_order.specialize(source / page_pipeline.LOWER, order)
    path = source / page_pipeline.VECTOR
    text = path.read_text()
    if plan["lanes"]:
        text = vector_lanes.edit(text, plan["lanes"])
    if plan["issue"]:
        text = vector_issue.edit(text, plan["issue"])
    path.write_text(text)
    page_pipeline.apply(source, plan["pipeline"])
    stripe_layout.apply(source, plan["stripe"])
