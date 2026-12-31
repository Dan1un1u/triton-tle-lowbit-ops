"""Validate private runs and remove all token IDs, questions, responses and UUIDs."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

STEM = "p800_history_640_depth3"
N = (24576, 32768)
SHORT = "931c29f9137bf594a4723f0c4747a3010795ef2805bb6c866af430d53aaa254e"
LONG = "0aafa313f2fc7967a8ab4fd2955444754f886aad0511792ddd7fe36fd6397d72"
SAMPLE = "7f7a0bd03836f79b3ba899e644b01ce4b2a23b2e6c6422ef93cc1db15f4dd767"
BINARIES = dict(binary=LONG, early=SHORT, sampler=SAMPLE)
# Wall time includes service overhead; never synthesize it from the other two.
CLOCKS = ("prefill_s", "decode_s", "wall_s")


def stamp(x):
    return sha256(json.dumps(x, separators=(",", ":")).encode()).hexdigest()


def load(path):
    return json.loads(path.read_bytes())


def dump(path, obj):
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n").encode())


def csv_write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def first(a, b):
    assert len(a) == len(b) == 128
    return next((i for i, (p, q) in enumerate(zip(a, b)) if p != q), -1)


def verify_o_consumer(shadow):
    receipt=shadow.get("o_consumer",[])
    assert len(receipt)==len({s["digest"] for s in receipt})==2, "Decode O not verified"
    assert all(s["layers"]==48 and s["layer_changes"]>0 for s in receipt)


def public(row, cfg, run, seq):
    assert row["arm"] in cfg["arms"] and row["case"] in cfg["indices"]
    assert row["token_sha"] == stamp(row["ids"]) and len(row["ids"]) == 128
    assert row["graph_replays"] == 127 and len(row["input_hash"]) == 64
    assert all(0 < row[k] < 3600 for k in CLOCKS)
    if cfg["pages"]:
        assert len(row["page"]) == 64
    score = row["score"]
    assert type(score["correct"]) is bool and 0 <= score["response_tokens"] <= 128
    rec = dict(run=run, seq=seq, case=row["case"], task=row["domain"], arm=row["arm"],
               phase=row["phase"], slot=row["slot"], page=row["page"] or "",
               input_sha256=row["input_hash"], output_sha256=row["token_sha"],
               correct=int(score["correct"]), aux=score.get("token_f1", score.get("fields")),
               before_eos=score["response_tokens"], replays=row["graph_replays"],
               **{k: row[k] for k in CLOCKS})
    if cfg["engine"] == "portable":
        assert (row["early"],row["long"],row["qk"]) == ([48]*2,[96]*2,192)
        m = row["region"]
        if row["arm"] in ("U","Z","n"):
            assert m["norm_calls"]==380
        assert m["reads"] == 96
        assert (m["key"], m["panels"]) == ((29, [395,705]) if row["arm"] in ("F", "r", "T", "U") else (24, [0,0]))
        if row["arm"] in ("C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W"):
            v = row["shadow"]
            assert v["layers"] == {str(8192*j): 48 for j in range(1, 5)}
            assert v["decode_layers"] == (48 if row["arm"] in ("C","M","N","m","n") else 0)
            if row["arm"] in "GILSW":
                mask=dict(G="qk",I="q",L="k",S="qv",W="kv")[row["arm"]]
                assert v["upstream"]=={"replaced":{c:192 for c in mask}}
            if row["arm"] in ("C","M","N","m","n"):
                verify_o_consumer(v)
            if row["arm"] in ("M","N","m","n"):
                names={"M":("expert",),"m":("qkv","o")}.get(row["arm"],("expert","qkv","o"))
                assert v["upstream"] == {"prefill":{op:192 for op in names},"capture":{op:48 for op in names}}
        totals = [sum(row[k].values()) for k in ("repaired", "targeted")]
        rec.update(table=m["key"], fallback_layers=totals[0], targeted_layers=totals[1])
    else:
        rec.update(table="", fallback_layers="", targeted_layers="")
    return rec


def export(out, paths, anchor, strict=True):
    assert __debug__
    out.mkdir(parents=True, exist_ok=False)
    anchor_data = load(anchor / (STEM+".json"))
    card = anchor_data["144"]["device_uuid"]
    assert card and anchor_data["191"]["device_uuid"] == card
    metadata, table, seen, by_case, signatures = {}, [], {}, {}, {}
    for src in paths:
        data = load(src/"results/study.json")
        assert not data.get("teacher_forced")
        assert data["device_uuid"] == card and data["graph"] == "FULL_DECODE_ONLY"
        assert data["completed"] and len(data["samples"]) > 0
        cfg = data["config"]
        if cfg["arms"] in ("U","Z","ZU","n"):
            from aligned_norm import files
            assert files(Path(__file__).resolve().parents[2], src, write=False) == cfg["aligned_norm"]
        if cfg["engine"] == "portable":
            expected = BINARIES
            assert cfg["arms"] not in ("R","r"), "Rejected at 8K or during model preheating"
            if cfg["arms"]=="T":
                trial = load(Path(__file__).parent/"evidence/interpolation_builds.json")[cfg["arms"]]
                expected = trial["binaries"]
                assert trial["name"] == {"r":"reverse_guard","T":"shift"}[cfg["arms"]]
                assert expected["binary"] != LONG and expected["early"] != SHORT
                assert expected["sampler"] == SAMPLE
            assert data["binaries"] == expected
        if cfg["engine"] == "portable":
            log = src.with_suffix(".log")
            audits = log.read_bytes().count(b"P800_MOE_SCALE_AUDIT ok gate_up down")
            assert audits == 48, (src.name, audits)
        else:
            audits = 0
        if cfg["pages"]:
            assert len(set(data["pages"].values())) == 4
        if cfg["panel"]=="unseen":
            lock=load(Path(__file__).parent/"lock.json")
            assert cfg["arms"] in lock["runs"] and cfg["dataset"]==lock["manifest"]
            assert cfg["pages"] and cfg["preheat"] and len(data["preheat"])==8
            assert all(data["preheat"][j][0]==cfg["arms"][(j+j//4)%len(cfg["arms"])] for j in range(8))
            assert all(lock["instrumentation"][f]==sig for f,sig in cfg["drivers"].items() if f!="lock.json")
            assert cfg["drivers"]["lock.json"]==sha256((Path(__file__).parent/"lock.json").read_bytes()).hexdigest()
        metadata[src.name] = dict(graph=data["graph"], vllm=data["vllm"],
                                  binaries=data["binaries"], signatures=data["signatures"],
                                  n=len(data["samples"]), config=cfg, audited_layers=audits,
                                  preheat=data.get("preheat", []))
        if "vendor_factor" in data:
            factor = data["vendor_factor"]
            names=cfg["arms"]
            restored={"X":(48,18432,18432),"Y":(96,240,192),"H":(96,18480,18480),
                      "O":(96,18624,18576),"J":(48,48,48),"K":(48,192,144),
                      "h":(144,18672,18624),"k":(48,192,144)}
            if names in ("h","k"):
                controls=load(Path(__file__).parent/"evidence/materialized.json")
                assert factor["recovered"]==144 and factor["retained_gains"]==48
                assert factor["materialized"]==controls["materialized"]
            assert (factor["methods"],factor["replacements"],factor["skipped_scales"])==restored[names]
            metadata[src.name]["vendor_factor"] = factor
        if cfg["arms"] in ("C","M","N","m","n","P","D","V","Q","G","I","L","S","W"):
            metadata[src.name]["overwrites"]=data["samples"][0]["shadow"]
        if cfg["arms"] == "D":
            metadata[src.name]["stable_checks"] = data["samples"][0]["shadow"]["stable"]
        if data.get("native"):
            metadata[src.name]["methods"] = {
                k: data["native"][k]["method"] for k in ("dense_probe","moe_probe")}
        if cfg["engine"]!="portable":
            used=metadata[src.name]["methods"]
            assert used["dense_probe"]==("CompressedTensorsLinearMethod" if cfg["arms"] in "BXHJ"
                                        else "UnquantizedLinearMethod")
            assert used["moe_probe"]==("KunlunCompressedTensorsW8A8Int8MoEMethod" if cfg["arms"] in "BYJKk"
                                      else "KunlunUnquantizedFusedMoEMethod")
        step = set()
        for seq, row in enumerate(data["samples"]):
            i, arm, phase = row["case"], row["arm"], row["phase"]
            key = (i, arm, phase)
            assert key not in step
            step.add(key)
            if cfg["pages"]:
                assert data["pages"][str(seq % 4)] == row["page"]
                assert row["slot"] == seq % 4
            if cfg["engine"] == "portable":
                m = row["region"]
                assert data["signatures"][str(m["key"])] == m["table"]
                assert signatures.setdefault(m["key"],m["table"]) == m["table"]
            assert seen.setdefault(i, (row["input_hash"],row["domain"])) == (row["input_hash"],row["domain"])
            row_key = arm if phase == "main" else arm+"."+phase
            assert row_key not in by_case.setdefault(i, {})
            by_case[i][row_key] = row
            table.append(public(row, cfg, src.name, seq))
        extra = cfg["indices"][:cfg["rotate"]*4] if cfg.get("all_pages") else []
        for p, items in (("main",cfg["indices"]),("repeat",cfg["indices"][:cfg["repeat"]*4]),
                         ("rotate",cfg["indices"][:cfg["rotate"]*4]),("rot2",extra),("rot3",extra)):
            assert {(i,a) for i,a,t in step if t == p} == {(i,a) for a in cfg["arms"] for i in items}
    assert len({v[0] for v in seen.values()}) == len(seen)
    assert len({v["config"]["dataset"] for v in metadata.values()}) == 1
    changes = []
    for case, items in sorted(by_case.items()):
        letters = sorted(items)
        for j, x in enumerate(letters):
            for y in letters[j+1:]:
                a, b = items[x], items[y]
                if a["arm"] != b["arm"] and a["phase"] != b["phase"]:
                    continue
                same = a["page"] == b["page"] if a["page"] and b["page"] else None
                if strict and same is not None:
                    offsets = {"main":0,"repeat":0,"rotate":1,"rot2":2,"rot3":3}
                    assert same == (offsets[a["phase"]] == offsets[b["phase"]]), (case,x,y)
                index = first(a["ids"], b["ids"])
                changes.append(dict(case=case, left=x, right=y, page_equal=same, first=index,
                                    by_eos=int(0 <= index <= min(a["score"]["response_tokens"],
                                                                b["score"]["response_tokens"]))))
    dump(out/"runs.json", dict(same_physical_device=True, runs=metadata))
    csv_write(out/"requests.csv", table)
    if changes:
        csv_write(out/"forks.csv", changes)
    print("EXPORTED", len(table), len(changes), Counter(r["arm"] for r in table))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("anchor", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--allow-different-pages", action="store_true")
    args = parser.parse_args()
    export(args.out, args.runs, args.anchor, not args.allow_different_pages)
