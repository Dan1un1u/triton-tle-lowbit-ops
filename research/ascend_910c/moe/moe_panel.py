"""Unforced, 32K+128 graph replay panel. This module has no labels or scorers."""
import json
from hashlib import sha256
from pathlib import Path
from e2e_bench_common import token_hash, METRICS

HERE = Path(__file__).resolve().parent
ROOT = Path("/result")


def prompts(spec):
    blob = (HERE/"questions.json").read_bytes()
    assert sha256(blob).hexdigest() == spec["questions"]
    rows = json.loads(blob)
    assert len(rows) == len({x[1] for x in rows}) == spec["total"]
    assert all(len(ids)==32768 and key==token_hash(ids) for task,key,ids in rows)
    selected = rows[spec["first"]:spec["last"]]
    if spec["reverse"]:
        selected.reverse()
    assert len(selected) == spec["last"] - spec["first"] > 0
    return selected


def store(out, item, meta, tokens, proof):
    domain, key, _ = item
    assert len(tokens)==128 and token_hash(tokens)==meta["output_token_sha256"]
    assert all(0 < meta[k] < 600. for k in ("prefill_s", "decode_s", "wall_s"))
    assert all(p["replays"]==127 for p in proof)
    assert [p["rank"] for p in proof] == [0,1]
    record = {"domain":domain, "input":key, "generated":list(tokens),
              "output":meta["output_token_sha256"], "metrics":{k:meta[k] for k in METRICS},
              "proof":proof}
    out.write(json.dumps(record,separators=(",",":"))+"\n")
    out.flush()


def controls(engine, sampler, arm, request, status):
    import torch
    spec = json.loads((HERE/"moe_panel.json").read_text())
    rows = prompts(spec)
    engine.collective_rpc("moe_memory",args=(True,),timeout=60)
    with (ROOT/"answers.jsonl").open("x") as out:
        for i,item in enumerate(rows,1):
            before = status()
            meta, tokens = request(engine,item[2],sampler,arm,f"natural-{i}")
            after = status()
            proof = [dict(rank=r,replays=after[r]-before[r]) for r in (0,1)]
            store(out,item,meta,tokens,proof)
            if i%8==0 or i==len(rows):
                print("MOE_CONTROL",i,round(meta["wall_s"]*1e3,2),flush=True)
    memory = sorted(engine.collective_rpc("moe_memory",args=(False,),timeout=60))
    return {"panel":spec,"requests":len(rows),"peak_memory":memory}


def fusion(arm, plan, request, set_prompt, generated):
    spec = plan["panel"]
    cases = prompts(spec)
    peaks = [[0,0,0],[1,0,0]]
    template = None
    with (ROOT/"answers.jsonl").open("x") as out:
        for i,item in enumerate(cases,1):
            set_prompt(item[2])
            row = request(arm, f"document-{i}",free=True)
            assert not row["fixed_decode_workers"] and row["decode_graph_replays"] == 127
            proof = []
            for details in row["pv_workers"]:
                rank = details["rank"]
                w = details["moe"]
                assert w["choice"]==arm and set(w["layers"].values())=={48}
                if arm != "base":
                    assert w["actual"]["coverage"]==list(range(48))
                peaks[rank][1] = max(peaks[rank][1],w["max_allocated"])
                peaks[rank][2] = max(peaks[rank][2],w["max_reserved"])
                graph = w["actual"].get("graph", {})
                protected = sum(h == plan["attention"] for _, _, h in details["hits"])
                assert protected == 108 and w["loaded"]["down"] == details["reduction"]["binary"]
                assert len(details["hits"]) == 144
                proof.append(dict(rank=rank,replays=row["host_proof"][rank][1],
                                  down=w["loaded"]["down"], orbit=protected, covered=len(details["hits"]),
                                  objects=w["actual"].get("objects", {}), graph=graph,
                                  columns=w["actual"].get("columns",{}),
                                  epilogue=w["actual"].get("epilogue",{}),
                                  vector=w["loaded"]["vector"],activation=w["actual"].get("activation",{}),
                                  typed=row["host_proof"][rank][2], layers=w["layers"],
                                  plan=w["loaded"]["plan"], algorithm=w["actual"]["algorithm"]))
            if template is None:
                template = [p["moe"] for p in row["pv_workers"]]
            store(out,item,row,generated(),proof)
            if i%8==0 or i==len(cases):
                print("MOE_DOCUMENT",arm,i,round(row["wall_s"]*1e3,2),flush=True)
    return {"panel":spec,"requests":len(cases),"peak_memory":peaks,"workers":template,
            "witness_protocol":5}
