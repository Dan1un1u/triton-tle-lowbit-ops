"""Offline verifier for unforced per-question results. No raw text or token streams leave the host."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
from statistics import median
import struct

from check_model import KEYS, summarize

SCORERS = {
    "long": "c87c04cc47e3b0b82e4e8f8197941cf5384ebc53482194acadd04d7cc629d1f6",
    "lookup": "31b97f40d0f6961635d6a225a16507f70d1d251bdc747384a0aba4adbca0cc7d",
    "short": "ba290e1f3e3997d373459913a4de2dbc59e77aaf854e61a47d44bce8202128a2",
}


def pin(f):
    return sha256(f.read_bytes()).hexdigest()


def token_hash(ids):
    return sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def rules(panel):
    result = {}
    for kind, expected in SCORERS.items():
        path = panel/f"score_{kind}.py"
        assert pin(path) == expected
        spec = importlib.util.spec_from_file_location("task_"+kind, path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        result[kind] = mod.benchmark_score
    return result


def graph(result, arm, board):
    assert result["completed"]
    setup = result["setup"] if arm == "bf16" else result["config"]
    assert (setup["graph"], setup["prefill_chunk"], setup["input_tokens"], setup["output_tokens"]) == (
        "FULL_DECODE_ONLY", 32768, 32768, 128)
    opts = setup["config"]
    assert not opts["enable_prefix_caching"] and not opts["enforce_eager"]
    assert (opts["tensor_parallel_size"], opts["max_num_seqs"], opts["dtype"]) == (2,1,"bfloat16")
    assert opts["model"] == ("/models/float" if arm=="bf16" else "/models/int8")
    e = result["evaluation"]
    peaks = e["peak_memory"]
    assert [x[0] for x in peaks] == [0,1] and all(0 < x[1] <= x[2] for x in peaks)
    report = dict(arm=arm, board=board, peak_memory=peaks, trajectory=result["trajectory_sha256"],
                  config={k:v for k,v in setup.items() if k!="config"}, runtime=opts)
    if arm in ("bf16", "w8a8"):
        spec = e["panel"]
        assert (spec["board"], spec["arm"], spec["dies"]) == (board,arm,[2*board,2*board+1])
        assert len(result["samples"]) == spec["fixed"]
        for r in result["samples"]:
            assert r["replays"] == [127,127] and r["output_token_sha256"] == result["trajectory_sha256"]
        report["fixed_ms"] = [[x[k]*1000 for k in KEYS] for x in result["samples"]]
        if arm == "w8a8":
            assert result["board"] == board
            assert [x["rank"] for x in result["identity"]["backend"]] == [0,1]
            assert all(x["count"] == 48 for x in result["identity"]["backend"])
            report["identity"] = result["identity"]
        else:
            assert result["physical_devices"] == spec["dies"] and result["arm"] == arm
    else:
        core = summarize(result)
        assert core["choice"] == arm and core["board"] == board and core["mode"] == "panel"
        assert e["panel"] == result["moe_plan"]["panel"]
        assert [w["rank"] for w in e["workers"]] == [0,1]
        for w in e["workers"]:
            assert w["choice"]==arm and w["probe"] == "off"
            assert w["loaded"] == core["audit"][arm][w["rank"]]["loaded"]
        report["witness_protocol"] = e.get("witness_protocol",1)
        assert report["witness_protocol"] in (1,2,3,4,5)
        report["dispatch"] = core
    return report


def check_worker(p, worker, protocol):
    assert p["typed"]==127 and p["plan"]==worker["loaded"]["plan"]
    assert p["algorithm"]==worker["actual"]["algorithm"] and p["layers"]==worker["layers"]
    assert set(p["layers"].values()) == {48}
    if protocol >= 5:
        assert p["vector"]==worker["loaded"]["vector"]
        assert p["activation"]==worker["actual"].get("activation",{})
    if protocol >= 4:
        assert p["epilogue"]==worker["actual"].get("epilogue",{})
    if protocol >= 3:
        assert p["columns"]==worker["actual"].get("columns",{})
    if protocol >= 2:
        assert (p["orbit"],p["covered"]) == (108,144)
        assert p["down"]==worker["loaded"]["down"]
        assert p["objects"]==worker["actual"].get("objects",{})
        assert p["graph"]==worker["actual"].get("graph",{})


def read(result_path, panel, tokenizer, arm, board):
    from tokenizers import Tokenizer
    result = json.loads(result_path.read_bytes())
    report = graph(result,arm,board)
    spec = result["evaluation"]["panel"]
    original = json.loads((panel/"panel.json").read_bytes())
    assert all(spec[k] == v for k,v in original.items())
    assert pin(panel/"key.json")==spec["key"] and pin(panel/"questions.json")==spec["questions"]
    assert pin(tokenizer)==spec["tokenizer"]
    tok = Tokenizer.from_file(str(tokenizer))
    scorers = rules(panel)
    key = json.loads((panel/"key.json").read_bytes())
    questions = json.loads((panel/"questions.json").read_bytes())
    assert len(key)==len(questions)==spec["total"]==len({q[1] for q in questions})
    first,last = spec["first"],spec["last"]
    assert 0<=first<last<=len(questions)
    indices = list(range(first,last))
    if spec["reverse"]:
        indices.reverse()
    raw = result_path.parent/"answers.jsonl"
    answers = raw.read_text().splitlines()
    assert len(answers) == result["evaluation"]["requests"] == len(indices)
    items = []
    for i,line in zip(indices,answers,strict=True):
        row = json.loads(line)
        domain,h,ids = questions[i]
        label,kind,target = key[h]
        assert label==domain==row["domain"] and len(ids)==32768 and token_hash(ids)==h==row["input"]
        generated = row["generated"]
        assert len(generated)==128 and token_hash(generated)==row["output"]
        proof = row["proof"]
        assert [p["rank"] for p in proof]==[0,1] and all(p["replays"]==127 for p in proof)
        if "dispatch" in report:
            for p,worker in zip(proof,result["evaluation"]["workers"],strict=True):
                check_worker(p,worker,report["witness_protocol"])
        grade = scorers[kind](tok,generated,target)
        assert isinstance(grade["correct"],bool)
        times = [round(row["metrics"][k]*1000,6) for k in KEYS]
        assert all(0<t<600000 for t in times) and times[2]+1.e-4>=times[0]+times[1]
        items.append([i,domain,int(grade["correct"]),sum(grade.get("field_mask",[])),row["output"],*times])
    report.update(panel=spec,scorers=SCORERS,result=pin(result_path),answers=pin(raw),
                  fields=["index","task","exact","fields8","output_hash","prefill_ms","decode_ms","wall_ms"],
                  pairs=items, median_ms=[median(x[j] for x in items) for j in (5,6,7)],
                  correct=dict(Counter(x[1] for x in items if x[2])))
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("result",type=Path)
    cli.add_argument("panel",type=Path)
    cli.add_argument("tokenizer",type=Path)
    cli.add_argument("arm")
    cli.add_argument("board",type=int)
    cli.add_argument("destination",type=Path)
    args = cli.parse_args()
    res = read(args.result,args.panel,args.tokenizer,args.arm,args.board)
    with args.destination.open("x") as f:
        json.dump(res,f,separators=(",",":"))
    print(args.arm, len(res["pairs"]), res["median_ms"], res["correct"], res["peak_memory"])
