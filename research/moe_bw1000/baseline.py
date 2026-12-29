"""Summarize the unmodified S296 shadow and live run. No raw tensors or model text."""
from pathlib import Path
import argparse
import re
import hashlib
import json
from tally import fixed_receipt, read, save, sha


def preflight(folder):
    names=["op/op","mvshadow/mv-audit","mvshadow/page-audit","mvshadow/joint","tail-probe/wave-tail"]
    paths=[folder/(k+".json") for k in names]
    op,mv,k,j,t=[read(p) for p in paths]
    assert op["verified"] and k["verified"] and mv["verified"] and t["complete"]
    assert k["attention"]==mv["attention"]==op["binary"]
    assert mv["bus"]==k["bus"] and k["lengths_ok"] and mv["replays"]==k["replays"]==127
    assert k["choice"]==mv["page_choice"]=="flip8" and k["rows"]==mv["steps"]==6096
    assert mv["modes"]["gate"]==87 and mv["ranking"]["expert_mismatch"]==0
    assert mv["ranking"]["changed_weights"]==0 and mv["tests"]["gate"]["changed"]==0
    assert j["calls"]==192 and j["query_exact"] and j["page_bytes_exact"] and j["prefill_layout"]=="dpp16"
    assert t["timing"]["graph_replay_verified"] and all(x["timed"]==0 for x in t["tests"]["31"])
    info=dict(inputs={n:sha(p) for n,p in zip(names,paths)},attention=op["binary"],bus=mv["bus"],
              gate=mv["tests"]["gate"],ranking=mv["ranking"],o=mv["tests"]["o"],pages={
              key:k[key] for key in ("choice","library","rows","replays","mismatch_elements","worst_l2","l2")},
              qkv={field:j[field] for field in ("calls","query_exact","page_bytes_exact","prefill_layout")},
              tail=dict(mode=31,library=t["library"],comparison=t["tests"]["31"],layers=t["layers"],
                        median_batch_us={n:t["timing"]["median_us"][n] for n in ("0","31")}),layer47=[])
    for v in op["tests"]:
        assert v["layer"]==47 and v["time"]["graph_replay_verified"]
        acc=v["accuracy"]["1246"]
        assert acc["full_matches_ready"] and acc["same_l2"]<.01
        c={key:acc[key] for key in ("elements","same_l2","algorithm_l2","pv_only_l2","rescued_waves")}
        rows=v["time"]["samples_us"]
        c.update(keys=v["keys"],dtype=v["dtype"],variant=1246,samples_us={})
        for x in ("ready","full"):
            keys=["vendor_"+x,"pv1246_"+x]
            c[x]=dict(zip(["vendor_us","s296_us"],[v["time"]["median_us"][name] for name in keys]))
            c["samples_us"].update({name:rows[name] for name in keys})
        info["layer47"].append(c)
    assert len(info["layer47"])==8
    return info


def resources(path):
    text=path.read_text()
    fields=["VGPRs","ScratchSize","Occupancy","VGPRs Spill","LDS Size"]
    entries=[]
    for src in text.split("Function Name: ")[1:]:
        row={}
        for f in fields:
            pat=r"(?m)^\S+: remark:\s*"+re.escape(f)+r"(?: \[[^\]]*\])?\s*:\s*([0-9]+)"
            row[f]=int(re.search(pat,src)[1])
        entries.append(dict(symbol=src.split()[0],**row))
    assert entries
    return dict(log=sha(path),entries=entries)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("dest",type=Path)
    cli.add_argument("--shadow-only",action="store_true")
    a=cli.parse_args()
    result=preflight(a.folder)
    if not a.shadow_only:
        path=a.folder/"bridge-fixed/requests.json"
        result["fixed"]=fixed_receipt(read(path),path)
        assert result["fixed"]["bus"]==result["bus"] and result["fixed"]["PV"]==result["attention"]
    save(a.dest,result)
