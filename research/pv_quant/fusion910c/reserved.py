"""One held-out comparison with a pre-registered candidate and no tuning."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import campaign
import quality_matrix
import score
import tasks

DEFAULT = "92dcef4273f5891e"
# Frozen before either score was opened. Only the arithmetic of Prefill
# SwiGLU changes; both arms must use identical native inputs and evidence.
DIVISION = "75dbd54c5c549787"


def subset():
    # Only for this process. All three readers share campaign.SETS.
    campaign.SETS.clear()
    campaign.SETS.update(
        squad=("fresh", "fresh1/inputs", [60] * 3, 0),
        hotpot=("fresh", "fresh1/inputs", [64] * 8, 3),
    )


def validate(folder):
    if folder.name != "reserved692":
        raise ValueError("Supply the newly built reserved692 folder")
    for section, (_, _, counts, start) in campaign.SETS.items():
        for n, index in zip(counts, range(start, start + len(counts))):
            selected = tasks.select(folder, [("fresh", index, 0, n)])
            assert len(selected) == n and all(
                r["meta"]["domain"] == section for r in selected
            )


def run():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("native", "candidate", "report"))
    ap.add_argument("--board", required=True, type=int)
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--anchors", default="b")
    ap.add_argument("--flags", default="")
    ap.add_argument(
        "--secondary",
        action="store_true",
        help="Same 692 items and native runs, direct division in SwiGLU",
    )
    opt = ap.parse_args()
    name = "precise" if opt.secondary else "fused"
    if opt.secondary and opt.step == "native":
        ap.error("Reuse the existing native control for secondary analysis")
    root = opt.dir.resolve(strict=True)
    subset()
    validate(root)
    if opt.step != "report":
        mode, tag = ("native", "n") if opt.step == "native" else ("guard", name)
        sys.argv = [
            "campaign.py",
            mode,
            "--board",
            str(opt.board),
            "--assets",
            str(root),
            "--output",
            str(root),
            "--prefix",
            tag,
            "--anchors",
            opt.anchors,
            "--flags=" + opt.flags,
        ]
        campaign.main()
        return

    opts = SimpleNamespace(
        board=opt.board,
        output=root,
        native="n",
        prefix=name,
        sets=list(campaign.SETS),
        compare=None,
        original=False,
    )
    report = score.audit(opts)
    (root / f"{name}-summary.json").write_text(
        json.dumps(report, sort_keys=True, allow_nan=False)
    )
    groups, cfg, pilot, refs = quality_matrix.collect(
        root, opt.board, ["fused", name] if opt.secondary else [name], opts.sets
    )
    assert not pilot
    key = sha256(json.dumps(cfg["fused"], sort_keys=True).encode()).hexdigest()[:16]
    assert key == DEFAULT
    comp = [("fused", "native")]
    if opt.secondary:
        trial = dict(cfg[name])
        assert trial.pop("swiglu")["variant"] == "div"
        assert trial == cfg["fused"]
        key = sha256(json.dumps(cfg[name], sort_keys=True).encode()).hexdigest()[:16]
        assert key == DIVISION
        comp.extend([(name, "native"), (name, "fused")])
    data = quality_matrix.analyze(groups, comp)
    data.update(
        configs=cfg,
        board=opt.board,
        sources=refs,
        signature=key,
        manifest=tasks.RESERVED,
        by_source=quality_matrix.by_source(
            groups, comp, quality_matrix.squad_clusters(root)
        ),
    )
    assert data["exact"]["fused"]["n"] == data["exact"]["native"]["n"] == 692
    target = "heldout.json"
    if opt.secondary:
        prior = score.read(root / target)
        assert prior["board"] == opt.board and prior["signature"] == DEFAULT
        assert prior["manifest"] == tasks.RESERVED
        assert all(data["sources"][k] == v for k, v in prior["sources"].items())
        assert all(data["exact"][k] == v for k, v in prior["exact"].items())
        assert data["exact"][name]["n"] == 692
        target = "heldout-precise.json"
    (root / target).write_text(
        json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    run()
