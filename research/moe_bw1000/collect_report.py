"""Regenerate redacted BW1000 reports from private jobs without touching the GPU.

Private response logs, questions, inputs and weights stay in the workspace.
Run only with the local source tree for this research family, without -O.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys

import cold_cost
import flow
import issue_receipt
import milestone
import paired_trace
import research_check
import robustness
import sensor_panel
import summary
import tally


def decode_elf(folder,kind="handoff"):
    folder=folder.resolve(strict=True)
    image=(folder/"image.txt").read_text().strip()
    assert re.fullmatch(r"sha256:[0-9a-f]{64}",image)
    lab=Path(__file__).resolve().parent
    cmd=["docker","run","--rm","--pull","never","--network","none","--read-only",
         "--cpus","2","--memory","4g","--tmpfs","/tmp:rw,nosuid,nodev,size=1g",
         "--cap-drop","ALL","--security-opt","no-new-privileges","-e","HOME=/tmp",
         "-v",str(lab)+":/study:ro","-v",str(folder)+":/proof:ro",
         "--entrypoint","python3",image,"-B","/study/hip_decode_isa.py","/proof",kind]
    return json.loads(subprocess.check_output(cmd,timeout=180))


def clean_write(path,value):
    s=json.dumps(value,ensure_ascii=False,allow_nan=False)
    bad=r"(?i)/(root|tmp|dev/shm|home)/|[A-Za-z]:\\|password|bastion\.|token_ids|prompt_text|output_text"
    if re.search(bad,s):
        raise ValueError("refusing a non-aggregate export")
    with path.open("x",encoding="utf8") as g:
        g.write(s+"\n")


def panel_record(folder):
    """Use the path written by study_protocol.assess on a fresh checkout.

    Some historical jobs also exported a flat summary. If present it must
    agree with the signed-off directory and must never replace missing data.
    """
    canonical = tally.read(folder / "aggregate.json")
    legacy = folder.with_name(folder.name + ".json")
    if legacy.exists() and tally.read(legacy) != canonical:
        raise ValueError("flat and directory summaries disagree")
    return canonical


def records(root,prefix,through):
    if not __debug__:raise RuntimeError("enable assertions")
    if not re.fullmatch("[A-Za-z0-9_-]{1,48}",prefix):raise ValueError("bad prefix")
    assert through in research_check.STAGES
    def job(name):return root/"jobs"/(prefix+name)
    def read(k):return tally.read(root/(prefix+k+".json"))
    clean=through=="rebuild"
    selection=read("selection")
    assert selection["identity"]["candidate"] in issue_receipt.ISSUED
    fixed=tally.screen(job("ab")/"requests.json")
    trace=paired_trace.collect(job("ab"))
    out={"ab":fixed,"ab-timing":trace,"selection":selection,"dev":read("dev"),
         "single":read("single"),"-witness":read("-witness"),"co-elf":decode_elf(job("co"))}
    files={"op":"ffn-lab.json","dec":"ffn-dec-pair.json","co":"ffn-handoff.json"}
    for extra in ("","c") if clean else ("",):
        for tag,name in files.items():
            out[extra+tag+"-op"]=summary.extract(job(extra+tag)/name)
    profile=tally.read(job("pmc")/"ffn-pmc.json")
    out["-pmc"]=flow.candidates(tally.read(job("op")/files["op"]),profile)
    out["-dpmc"]=flow.decode_metrics(tally.read(job("dpmc")/"ffn-dec-pmc.json"),profile)
    flow.bind_hip(out["-dpmc"]["projection"],out["co-elf"])
    out["-accounting"]=milestone.combine(fixed,trace,out["op-op"],out["-pmc"],out["-dpmc"])
    loads=["op","ab","nat","witness","one","onenat"]
    if through!="fixed":
        for sel in ("d",) if through=="primary" else ("d","x"):
            k=sel+"-aggregate"
            out[k]=panel_record(root/(prefix+k))
            out[sel+"robust"]=robustness.read_panel(root/(prefix+k))
            loads.append(sel+"pair")
    if clean:
        loads+=["cop","deploy"]
        out["rebuild"]=read("rebuild")
        out["deploy"]=read("deploy")
        timings=[job(q) for q in ("dpair","xpair","deploy")]
        all_builds=cold_cost.builds([job(t) for t in files])
        builds,extra=cold_cost.split_builds(all_builds,selection["identity"]["hip"],
                                           milestone.external_wave(out["op-op"]))
        out["-formal-cost"]=dict(build=builds,runs={j.name:cold_cost.cold(j) for j in timings})
        if extra:out["-formal-cost"]["operator_only"]=extra
        out["-sensors"]={j.name:sensor_panel.scan(j) for j in timings}
    out["-loads"]=issue_receipt.chart([job(k) for k in loads])
    return out


def main():
    p=argparse.ArgumentParser()
    p.add_argument("workspace",type=Path)
    p.add_argument("prefix")
    p.add_argument("out",type=Path,help="New folder only. Contains aggregate JSON files.")
    p.add_argument("--through",choices=research_check.STAGES,default="rebuild")
    a=p.parse_args()
    if a.out.exists():p.error("choose an empty path")
    items=records(a.workspace.resolve(strict=True),a.prefix,a.through)
    a.out.mkdir(mode=0o700)
    for k,v in items.items():
        clean_write(a.out/(a.prefix+k+".json"),v)
    result=research_check.check(a.out,a.through,a.prefix)
    print(json.dumps(result,allow_nan=False,indent=2))


if __name__=="__main__":
    main()
