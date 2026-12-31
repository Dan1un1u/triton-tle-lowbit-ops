"""Build a self-contained, anonymous case explorer from published CSVs.

Run the primary audit first. The optional --pilot mode is for testing the
template before all panels exist. It cannot show validation speed or scores.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np

from analyse import as_rows, matrix, scores, speed_delta
from decision import forks
from dev_panel import ids as quick_ids
from decompose import aligned, load
from stats import compare, DOMAINS

HERE=Path(__file__).resolve().parent
BASIC=("FE","BF","AB","AF","BE","AE","FU","EZ","UZ")
EXTRA=("BC","CP","PV","VQ","QD","DE","FT","BN","Nn","MC")
ANCHOR="ABEF"
SERIES="ABEFZU"


def slots(rotation, data):
    """Also include additional flips that exist exclusively on shifted pages."""
    if not rotation:
        return {}
    result={}
    for r in as_rows(rotation/"requests.csv"):
        i=int(r["case"])
        a=r["arm"]
        assert a in "EF" and r["input_sha256"]==data[a][i]["input_sha256"]
        assert (r["page"]==data[a][i]["page"])==(r["phase"]=="main")
        key=i,r["phase"],a
        assert key not in result
        result[key]=int(r["correct"])
    assert len(result)==4*len(quick_ids())
    return {i:"".join(str(result[(i,p,a)]) for p in ("main","rotate") for a in "FE")
            for i in quick_ids()}


def pair(data,div,page,edge):
    a,b=edge
    ids,t,em=aligned(data,edge)
    info=compare(t,em[a],em[b])
    changes=[]
    key="".join(sorted(edge))
    for j,i in enumerate(ids):
        original=int(em[b][j]-em[a][j])
        step=""
        if page and edge=="FE":
            step=page.get(i,"")
        if not original and (not step or step[0]==step[1] and step[2]==step[3]):
            continue
        index,active=div[i,key]
        assert not original or (active and 0<=index<=127)
        def values(order):
            return "".join(data[x][i]["correct"] for x in order)
        changes.append([i,DOMAINS.index(t[j]),values(ANCHOR),values(edge),index,active,step])
    task=[]
    for name in DOMAINS:
        q=info["by_domain"][name]
        task.append([q[k] for k in ("left","right","lost","gained","n","change","ci")])
    total=sum(row[2] for row in task)+sum(row[3] for row in task)
    assert total==sum(r[3][0]!=r[3][1] for r in changes)
    return dict(main=[info[k] for k in ("left","right","change","ci")],tasks=task,cases=changes)


def cohort(folder,confirm=False,rotation=None):
    data,div=load(folder),forks(folder)
    n=576 if confirm else 384
    ids,_,_=aligned(data,sorted(data))
    assert ids==list(range(n))
    assert set(ANCHOR)<=set(data)
    phase=slots(rotation,data)
    means={}
    for a in SERIES:
        if a in data:
            group=[data[a][i] for i in ids]
            # Only expose clocks for the locked, nonconcurrent panel.
            means[a]=dict(em=scores(group)["macro"])
            if confirm:
                means[a]["time"]=matrix(group).mean(0).tolist()
    pairs=BASIC if confirm else BASIC+EXTRA
    arms={ab:pair(data,div,phase,ab) for ab in pairs if set(ab)<=set(data)}
    summary=dict(n=n,arms=arms,means=means)
    if confirm:
        doc=json.loads((folder/"confirm.json").read_bytes())
        assert doc["no_reused_input_digest"] and set(means)==set(ANCHOR)
        for a,d in means.items():
            assert abs(doc["runs"][a]["scores"]["macro"]-d["em"])<1e-12
            assert np.allclose(d["time"],[doc["runs"][a]["time_ms"][k]["mean"]
                                           for k in ("prefill","decode","wall")])
        contrast=doc["contrasts"]["EF"]
        assert abs(contrast["change"]+arms["FE"]["main"][2])<1e-12
        # Match the preregistered F-E bootstrap exactly for the reverse display.
        def reverse(interval):
            return [-x for x in reversed(interval)]
        for name,state in doc["contrasts"].items():
            ab=name[::-1]
            if ab in arms:
                arms[ab]["main"][3]=reverse(state["ci"])
                for j,task in enumerate(DOMAINS):
                    arms[ab]["tasks"][j][6]=reverse(state["by_domain"][task]["ci"])
        clock=contrast["clock"]
        check=speed_delta(*([data[a][i] for i in ids] for a in "EF"))
        assert np.allclose(clock["left_overhead_ci"],check["left_overhead_ci"])
        summary["cost"]=[clock["saved_ms"][2],clock["left_overhead"],clock["left_overhead_ci"]]
    else:
        # The E-F primary estimate in the diagnostic report is also F minus E.
        _,t,y=aligned(data,"EF")
        c=compare(t,y["E"],y["F"])
        arms["FE"]["main"][3]=[-z for z in reversed(c["ci"])]
        for j,name in enumerate(DOMAINS):
            arms["FE"]["tasks"][j][6]=[-z for z in reversed(c["by_domain"][name]["ci"])]
        if rotation:
            info=json.loads((rotation/"paired.json").read_bytes())
            summary["phase_base"]=-info["quality"]["primary"]["change"]
            summary["shifted"]=-info["quality"]["shifted"]["change"]
    return summary


def render(diag,validation=None,pages=None):
    payload={}
    if validation:
        assert pages
        payload["fresh"]=cohort(validation,True)
    payload["diag"]=cohort(diag,False,pages)
    raw=json.dumps(payload,separators=(",",":"),allow_nan=False)
    assert not re.search(r"[\da-f]{64}|<|>|&|[/\\]",raw)
    template=(HERE/"explore.template.html").read_text(encoding="utf8")
    assert template.count("__PANEL_DATA__")==1
    html=template.replace("__PANEL_DATA__",raw)
    assert len(html.encode("utf8"))<1_000_000
    return html


if __name__=="__main__":
    assert __debug__
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--pilot",type=Path)
    args=p.parse_args()
    base=HERE/"evidence"
    artifact=render(args.pilot) if args.pilot else render(
        base/"diagnosis",base/"confirmation",base/"phase_sweep")
    with args.output.open("xb") as out:
        out.write(artifact.encode("utf8"))
