"""Replicate one locked policy and compare to W8A8 on fresh matched questions.

No threshold search, selection by score, or pooling with the 1,627 development
items. The repeat of the original 692 is reported separately from the two
new 512-example HotpotQA shards. Each uses its own board-local control.
"""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import bridge
import campaign
import quality_matrix as qm
import reserved
import score
import tasks
from quality_check import check_matrix, UNSEEN


def choose(folder):
    if folder.name == "reserved692":
        reserved.subset()
        reserved.validate(folder)
        return tasks.RESERVED
    expected = tasks.CONFIRM[folder.name]
    campaign.SETS.clear()
    campaign.SETS["hotpot"] = ("fresh", "fresh1/inputs", [64] * 8, 0)
    seen = set()
    for index in range(8):
        rows = tasks.select(folder, [("fresh", index, 0, 64)])
        assert len(rows) == 64
        for r in rows:
            meta = r["meta"]
            key = meta["input_token_sha256"]
            assert meta["domain"] == "hotpot" and key not in seen
            seen.add(key)
    assert len(seen) == 512
    return expected


def start(opt, folder):
    mode, label = ("native", "n") if opt.step == "native" else ("guard", "bound")
    if mode == "guard":
        assert opt.flags and opt.anchors
        for ctx in (16384, 32768):
            path = folder / f"b{ctx}.path"
            src = (opt.anchors / path.name).resolve(strict=True)
            if not path.exists() and not path.is_symlink():
                path.symlink_to(src)
            assert path.resolve(strict=True) == src
    sys.argv = [
        "campaign.py",
        mode,
        "--board",
        str(opt.board),
        "--assets",
        str(folder),
        "--output",
        str(folder),
        "--prefix",
        label,
        "--flags=" + opt.flags,
    ]
    campaign.main()


def audit(folder, board):
    labels = list(campaign.SETS)
    opts = SimpleNamespace(
        board=board,
        output=folder,
        native="n",
        prefix="bound",
        sets=labels,
        compare=None,
        original=False,
    )
    evidence = score.audit(opts)
    (folder / "bound-summary.json").write_text(
        json.dumps(evidence, sort_keys=True, allow_nan=False)
    )
    group, cfg, pilot, refs = qm.collect(folder, board, ["bound"], labels)
    assert not pilot and bridge.tag(cfg["bound"]) == bridge.BOUND
    for domain, index, _ in campaign.parts():
        obj = score.read(score.pointer(folder, f"bound-{domain}{index}"))
        bridge.check_report(obj)
    return group, cfg, refs


def main(opt):
    root = opt.directory.resolve(strict=True)
    names = ["reserved692"] if opt.repeat else list(tasks.CONFIRM)
    merged, references, hashes = {}, {}, {}
    sig = None
    for name in names:
        folder = root / name
        hashes[name] = choose(folder)
        if opt.step != "report":
            start(opt, folder)
            continue
        group, cfg, refs = audit(folder, opt.board)
        if sig is None:
            sig = cfg
        assert sig == cfg
        references[name] = refs
        for task, rows in group.items():
            for arm, answers in rows.items():
                target = merged.setdefault(task, {}).setdefault(arm, {})
                assert target.keys().isdisjoint(answers.keys())
                target.update(answers)
    if opt.step != "report":
        return
    comparisons = [("bound", "native")]
    data = qm.analyze(merged, comparisons)
    if opt.repeat:
        data["by_source"] = qm.by_source(
            merged, comparisons, qm.squad_clusters(root / "reserved692")
        )
    check_matrix(data, UNSEEN if opt.repeat else {"hotpot": 1024})
    data.update(
        configs=sig,
        board=opt.board,
        sources=references,
        signature=bridge.BOUND,
        manifests=hashes,
        protocol="replicate-692" if opt.repeat else "after-2740-hotpot-v1",
    )
    path = root / ("repeat692.json" if opt.repeat else "fresh1024.json")
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(path.name, data["exact"], data["paired"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("step", choices=("native", "candidate", "report"))
    ap.add_argument("--board", required=True, type=int)
    ap.add_argument("--directory", type=Path, required=True)
    ap.add_argument("--anchors", type=Path)
    ap.add_argument("--flags", default="")
    ap.add_argument("--repeat", action="store_true")
    main(ap.parse_args())
