"""Verify all-layer witness, score-format isolation, writeback, and cross-kernel diagnostics.

Export no prompts, generated text, activations, local paths, or model parameters.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

import layer_plan
import score

HERE = Path(__file__).resolve().parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def errors(rows, name):
    diffs = [x[name] for x in rows]
    energy = sum(d["reference_sq"] for d in diffs)
    assert energy > 0
    for d in diffs:
        assert d["reference_sq"] > 0 and math.isclose(
            d["l2"] ** 2, d["error_sq"] / d["reference_sq"], abs_tol=1e-12)
    return dict(worst=max(x["l2"] for x in diffs),
                pooled=math.sqrt(sum(d["error_sq"] for d in diffs) / energy),
                above_or_equal_1pct=sum(x["l2"] >= .01 for x in diffs))


def evidence(root, tag, legacy=None):
    path = score.pointer(root, tag)
    data = score.read(path)
    score.check_cfg(data, data["physical_board"])
    cfg = data["pv"]
    assert data["retrieval_completed"] and cfg["all_documents"]
    by_case = data["retrieval"]
    rows = [x for r in by_case for x in score.tensor_rows(path.parent, r)]
    out = dict(board=data["physical_board"], source=digest(path), requests=len(by_case),
               matched_c8_tensors=len(rows), maximum=max(x["l2"] for x in rows),
               changed_masks=sum(z["tensors"]["flag_diff"] for z in by_case),
               fp16_scores=cfg.get("fusion_policy", {}).get("fp16_scores", False),
               above_or_equal_1pct=sum(x["l2"] >= .01 for x in rows))
    if not cfg.get("fusion_capture"):
        return out
    assert len(by_case) == 1
    file, = path.parent.glob("torch-*/results.json")
    result = score.read(file)
    def source(folder):
        return b"".join((folder / name).read_bytes() for name in (
            "reference.py", "torch_variant.py", "layer_plan.py", "../protected910c/contract.py"))
    pin = sha256(path.read_bytes() + source(HERE))
    if result["pin"] != pin.hexdigest() and legacy is not None:
        # Old, mixed-score captures used the c76fd25 oracle, before FP16 support.
        assert not out["fp16_scores"]
        oracle = source(legacy)
        assert sha256(oracle).hexdigest() == "0bc1922a30bb7c1d6d8c050664d067fc131601554e69947f185f3a0645fbda7e"
        pin = sha256(path.read_bytes() + oracle)
        out["reference_commit"] = "c76fd25"
    assert result["pin"] == pin.hexdigest()
    ref = result["rows"]
    assert len(ref) == 288
    assert {(x["rank"], x["layer"], x["context"]) for x in ref} == {
        (r, i, c) for r in (0, 1) for i in range(48) for c in layer_plan.LENGTHS}
    for x in ref:
        assert x["shape"] == [8192, 16, 128]
        assert x["binary"] == layer_plan.proof(cfg, "guard", x["layer"], x["context"])
        assert x["arm"] == layer_plan.select(cfg, "guard", x["layer"], x["context"])
    def stats(items):
        return dict(n=len(items), torch=errors(items, "vs_torch"), c8=errors(items, "vs_c8"),
                    fallback_pairs=sum(x["fallback_pairs"] for x in items),
                    changed_pairs=sum(x["changed_pairs"] for x in items))
    out.update(reference_sha=digest(file), pin=result["pin"], all=stats(ref),
               hits=dict(Counter(x["arm"] for x in ref)),
               by_context={c:stats([x for x in ref if x["context"] == c]) for c in layer_plan.LENGTHS})
    assert out["all"]["torch"]["above_or_equal_1pct"] == 0
    return out


def isolated(path):
    result = score.read(path)
    assert len(result["rows"]) == 96
    assert {(z["rank"], z["layer"]) for z in result["rows"]} == {
        (r, i) for r in (0, 1) for i in range(48)}
    assert result["queries"] == 48
    assert len({v for z in result["rows"] for v in z["qkv"]}) >= 96
    summary = dict(sha=digest(path), input=result["input"], valid=result["valid"],
                   n_rank_layers=96, queries=result["queries"], errors={})
    for name, item in result["overall"].items():
        by_metric = {}
        for metric, key in (("error_raw", "raw"), ("error_full", "int8_qk_full")):
            a = sum(r["results"][name][metric] for r in result["rows"])
            b = sum(r["results"][key]["norm"] for r in result["rows"])
            assert math.isclose(math.sqrt(a/b), item[metric+"_l2"])
            by_metric[metric+"_l2"] = math.sqrt(a/b)
        summary["errors"][name] = dict(by_metric, clipped=item.get("clipped", 0))
    return summary


def writers(root, check, value_path, token_path):
    case = score.pointer(root, check)
    meta = score.read(case)
    board = meta["physical_board"]
    score.check_cfg(meta, board)
    assert meta["retrieval_completed"] and meta["pv"]["token_writer"]["debug"]
    summary = dict(board=board, engine=digest(case), compared=meta["token_proof"],
                   prefill_checked=[w["v_checked"] for w in meta["pv_shadow"]])
    for op, path in (("value", value_path), ("token", token_path)):
        data = score.read(path)
        info = meta["pv"][op+"_writer"]
        assert data["completed"] and data["board"] == board
        assert info["binary"] == data["binary"] and info["proof"] == digest(path)
        def compact(d):
            for k, series in d["ms"].items():
                assert len(series) and min(series)>0
                assert math.isclose(median(series) * 1e3, d["median_us"][k])
            return dict(checks=d["checks"], median_us=d["median_us"],
                        n={k:len(v) for k,v in d["ms"].items()})
        summary[op] = dict(info, pilots={k:compact(v) for k,v in
            data.get("modes", {"bf16":data}).items()})
    return summary


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--witness", nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--isolation", type=Path, nargs=2, required=True)
    ap.add_argument("--writers", nargs=3)
    ap.add_argument("--legacy-reference", type=Path)
    ap.add_argument("--save", type=Path, required=True)
    args = ap.parse_args()
    report = dict(operator={x:evidence(args.output, x, args.legacy_reference) for x in args.witness},
                  isolated=[isolated(p) for p in args.isolation])
    assert report["isolated"][0]["input"] != report["isolated"][1]["input"]
    if args.writers:
        name, value, token = args.writers
        report["writers"] = writers(args.output, name, Path(value), Path(token))
    args.save.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False)+"\n")
