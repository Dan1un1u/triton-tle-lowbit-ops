"""Audit output stability across boards and separate the two log-mass limits.

No prompts, labels, generated sequences or per-example identifiers are saved.
Host submission differs between 'ordered' and 'bound'. The host-only controls
in bridge.py are required before treating their difference as informative.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import bridge
from campaign import parts, SETS
from quality_check import check_matrix, MAIN
import quality_matrix as qm
from score import check_cfg, pointer, read
from seeded import SEEDS
from upper_mass import prior_signature


def check_answers(raw, requested):
    # The retrieval driver returns before the separate timing-only completed
    # flag. Require its own completion marker and the exact requested batch.
    assert raw["retrieval_completed"] is True and not raw["samples"]
    assert len(raw["retrieval"]) == sum(int(x.split(":")[-1]) for x in requested)
    assert not raw["pv"].get("trajectory_capture")


def load(root, board, labels, domains):
    data, config, pilot, sources = qm.collect(root, board, labels, domains)
    assert bridge.tag(config["bound"]) == bridge.BOUND
    if "bound9" in labels:
        assert bridge.tag(config["bound9"]) == bridge.BOUND9
        assert config["bound9"] == dict(config["bound"], orbit=config["bound9"]["orbit"])
    codes = {}
    models = set()
    for label in labels:
        arm = codes[label] = {ds: {} for ds in domains}
        for ds, index, requested in parts():
            if ds not in domains:
                continue
            name = f"{label}-{ds}{index}"
            path = pointer(root, name)
            assert sha256(path.read_bytes()).hexdigest() == sources[name]
            raw = read(path)
            models.add(check_cfg(raw, board))
            check_answers(raw, requested)
            assert qm.signature(raw) == config[label]
            if label in ("bound", "bound9"):
                bridge.check_report(raw)
                if label == "bound" and "ordered" in labels:
                    spec = config[label].copy()
                    assert spec.pop("binding") == bridge.PINS
                    assert prior_signature(spec, raw["pv"]["mass_limits"]) == qm.policy(
                        config["ordered"]
                    )
            else:
                assert label == "ordered" and not raw["pv"].get("mass_limits")
                assert not raw["pv"].get("verified_host")
            for row in raw["retrieval"]:
                item = row["guard"]
                assert item["graph_replays"] == 127 and item["calls"] == [144, 144]
                key = row["input_token_sha256"]
                assert key not in arm[ds] and key in data[ds][label]
                output = item["output_token_sha256"]
                assert len(bytes.fromhex(output)) == 32
                arm[ds][key] = output
        assert all(set(arm[k]) == set(data[k][label]) for k in domains)
    (model,) = models
    return data, codes, config, pilot, sources, model


def agree(a, b, left, right):
    assert a.keys() == b.keys() == left.keys() == right.keys()
    changed = {k for k in a if a[k] != b[k]}
    scores = {k for k in left if left[k]["correct"] != right[k]["correct"]}
    assert scores <= changed
    return dict(n=len(a), changed_tokens=len(changed), changed_correctness=len(scores))


def report(first, second, board, other_board, extra=None):
    assert board != other_board
    domains = list(SETS)
    labels = ["ordered", "bound"]
    data, ids, cfg, pilot, sources, model = load(first, board, labels, domains)
    other, copy, sc, old, refs, baseline = load(second, other_board, ["bound"], domains)
    assert cfg["bound"] == sc["bound"] and baseline == model
    assert not (pilot and old) or pilot == old
    assert qm.squad_clusters(first) == qm.squad_clusters(second)
    pairs = [("ordered", "native"), ("bound", "native"), ("bound", "ordered")]
    result = qm.analyze(data, pairs)
    result["by_source"] = qm.by_source(data, pairs, qm.squad_clusters(first))
    if pilot or old:
        from confirm_gate import remove_pilot

        result["without_pilot"] = qm.analyze(remove_pilot(data, pilot or old), pairs)
        result["pilot_excluded"] = dict.fromkeys(MAIN, 16)
    result.update(
        board=board,
        other_board=other_board,
        configs=cfg,
        model=model,
        sources=sources,
        other_sources=refs,
        same_policy={},
        change_policy={},
    )
    check_matrix(result, MAIN)
    for domain, rows in data.items():
        z = agree(
            ids["bound"][domain],
            copy["bound"][domain],
            rows["bound"],
            other[domain]["bound"],
        )
        z["native_score_changes"] = sum(
            rows["native"][k]["correct"] != other[domain]["native"][k]["correct"]
            for k in rows["native"]
        )
        result["same_policy"][domain] = z
        result["change_policy"][domain] = agree(
            ids["bound"][domain], ids["ordered"][domain], rows["bound"], rows["ordered"]
        )
    seen = {q for row in data.values() for q in row["native"]}
    assert len(seen) == sum(MAIN.values())
    merged = {k: {} for k in data["records"]}
    result["extra"] = {}
    extra_root = extra if extra is not None else first
    for seed in SEEDS:
        part, new_ids, extra_cfg, ignored, used, src = load(
            extra_root / str(seed), board, labels, ["records"]
        )
        assert not ignored and model == src and extra_cfg == cfg
        group = part["records"]
        keys = group["native"].keys()
        assert len(keys) == 216 and seen.isdisjoint(keys)
        seen.update(keys)
        for label, scores in group.items():
            merged[label].update(scores)
        result["extra"][str(seed)] = dict(
            sources=used,
            metrics=qm.tables(group, pairs),
            drift=agree(
                new_ids["bound"]["records"],
                new_ids["ordered"]["records"],
                group["bound"],
                group["ordered"],
            ),
        )
    result["additional_records"] = qm.tables(merged, pairs)
    return result


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--primary", required=True, type=Path)
    p.add_argument("--replica", required=True, type=Path)
    p.add_argument("--extra", type=Path, help="Root of both additional lookup sets. Defaults to primary.")
    p.add_argument("--board", required=True, type=int)
    p.add_argument("--other-board", required=True, type=int)
    p.add_argument("--save", required=True, type=Path)
    opt = p.parse_args()
    summary = report(opt.primary, opt.replica, opt.board, opt.other_board, opt.extra)
    assert not opt.save.exists()
    opt.save.write_text(
        json.dumps(summary, sort_keys=True, allow_nan=False, indent=2) + "\n"
    )
    print("SAME", summary["same_policy"], flush=True)
