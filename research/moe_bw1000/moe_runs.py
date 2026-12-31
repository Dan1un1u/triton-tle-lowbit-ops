"""Print or execute named BW1000 MoE runs in a private workspace.

Launch.py is the single authority for the device and model options. This
driver only wires together the evidence and pins the experimental controls.
"""
import argparse
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys

LAB=Path(__file__).resolve().parent
STAGES=("capture","proof","counters","fixed","isolate","screen","witness","single","lock","primary","independent")


def artifact(a,name):
    if not re.fullmatch("[a-zA-Z0-9_-]{0,48}",a.prefix):
        raise ValueError("use a short file prefix without separators")
    return a.workspace.resolve()/(a.prefix+name)


def commands(a):
    from ffn_recipe import physical
    cached=getattr(a,"native_control",None)
    if cached and (a.stage!="screen" or a.panel):
        raise ValueError("cached quality controls apply only to the 16-item development screen")
    def path(name):
        item=artifact(a,name)
        return item.parent/"jobs"/item.name
    name=a.candidate
    mode=str(a.tail)
    choice=getattr(a,"down_schedule",None)
    if choice and name!="p_duet":
        raise ValueError("the additional Down schedule is only available with p_duet")
    schedule=("--down-schedule",choice) if choice else ()
    encoder=getattr(a,"encode_schedule",None)
    if encoder:
        if name!="p_duet" or encoder!="guarded":
            raise ValueError("only p_duet has an admitted alternate encoder")
        schedule+=("--encode-schedule",encoder)
    budget=getattr(a,"wave_budget",None)
    if budget:
        if encoder!="guarded":raise ValueError("the capacity recipe requires M235 encoding")
        schedule+=("--wave-budget",budget)
    if name=="p_duet" and a.stage not in ("proof","capture") and not getattr(a,"print_only",True):
        op=json.loads((path("op")/"ffn-lab.json").read_bytes())
        assert op["verified"] and op.get("encoding",{}).get("name")==encoder
        assert op.get("wave_budget",{}).get("policy")==budget
        if encoder:
            from ffn_encoder_live import validate
            validate(op)
    gate=getattr(a,"gate_schedule",None)
    if gate:
        if name not in ("p_issue","p_duet"):
            raise ValueError("Gate schedule requires an issue candidate")
        schedule+=("--gate-schedule",gate)
        if a.stage not in ("proof","capture") and not getattr(a,"print_only",True):
            from ffn_issue_live import identity
            op=json.loads((path("op")/"ffn-lab.json").read_bytes())
            assert op["verified"] and identity(op["gate_issue"])==gate
    if choice and a.stage not in ("proof","capture") and not getattr(a,"print_only",True):
        p=json.loads((path("op")/"ffn-lab.json").read_bytes())
        assert p["verified"] and p["down_issue"]["key"]==choice
    physical(["s296",name+"+cross"],a.tail)
    cap=a.inputs.resolve() if a.inputs else path("capture")/"moe-input"
    prefix=[sys.executable,"-B"]
    def tool(filename,*args):
        return prefix+[str(LAB/filename)]+list(map(str,args))
    def launch(job,*args):
        return tool("launch.py","--ref-src",a.ref_src.resolve(),"--root",a.reference.resolve(),
                    "--gpu",a.gpu,"--cases",a.cases.resolve(),"--out",path(job),*args)
    def lab(job,n,*args,arms=()):
        return launch(job,"--inputs",cap,*(("--arms",*arms) if arms else ()),
                      "--rounds",n,"lab",*args)
    isolate=name!="pd16" and a.tail%4==0
    arms=["s296","tier61"]+(["pd16"] if isolate else [])+[name]
    product=a.tail==164
    if name in ("p_top8","p_issue","p_duet"):
        arms.insert(-1,"p_u1")
        if name in ("p_issue","p_duet"): arms.insert(-1,"p_top8")
        if name=="p_duet": arms.insert(-1,"p_issue")
        if not product: raise ValueError("use the qualified product reader with Top8")
    serving=("--issue-serving",) if name in ("p_issue","p_duet") else ()
    proof=("--op-proof",path("op"),"--decode-proof",path("dec"),
           "--packed-decode",mode,"--compact-proof",path("co"))
    pairs=("--telemetry",*serving,"--arms","s296",name+"+cross","--decode-pair","rgt",*proof)
    registry=artifact(a,"selection.json")
    if a.stage=="capture":
        yield launch("capture","--trace-decode","--trace-post","capture")
    elif a.stage=="proof":
        external=getattr(a,"external_restore",None)
        endpoint=["--external-restore",external] if external else []
        yield lab("op",21,"--parts","--boundary","--burst",3,
                  "--vendor-solution","13001+23001","--materialized",*schedule,*endpoint,arms=arms)
        yield lab("dec",57,"--decode","--decode-chain","--burst",4)
        yield lab("co",55,"--decode","--shared-dw","--compact-tail","--burst",4,
                  *(["--forward-product"] if product else []))
    elif a.stage=="counters":
        yield lab("pmc",5,"--pmc",*schedule,arms=arms)
        yield lab("dpmc",57,"--decode","--pmc","--tail-pmc",mode,"--burst",4)
    elif a.stage=="fixed":
        yield launch("ab",*pairs,"--rounds",16,"--verify-projection","--profile-pair","fixed")
    elif a.stage=="isolate":
        if not isolate or product:
            raise ValueError("requires a P16 K64 candidate different from pd16")
        # The two experimental arms must share exactly the same row-major
        # Decode graph. Do not quote this as the single-layout speedup.
        yield launch("abc","--telemetry","--arms","s296","pd16+cross",name+"+cross",
                     "--decode-pair","rgt",*proof[:4],"--rounds",14,"--verify-projection","fixed")
    elif a.stage=="screen":
        if cached:
            if not a.print_only:
                from dev_trend import control
                control(cached,"native")
                if artifact(a,"-trend.json").exists():
                    raise FileExistsError("use a fresh development prefix")
        else:
            yield launch("bf","--telemetry","--limit",16,"bf16")
        yield launch("nat",*pairs,"--limit",16,"--audit-dev","natural")
        if cached:
            yield tool("dev_trend.py","--native",cached.resolve(),"--pair",path("nat"),
                       "--out",artifact(a,"-trend.json"))
        else:
            yield tool("devpanel.py",path("bf"),artifact(a,"dev.json"),"--model",path("nat"))
    elif a.stage=="witness":
        if not product or name not in ("p_issue","p_duet","p_top8"):
            raise ValueError("witness requires the 13/164 route")
        yield launch("witness",*(x for x in pairs if x!="--issue-serving"),
                     "--limit",16,"--audit-dev","--value-audit","natural")
        yield tool("witness_check.py",path("witness"),path("nat"),artifact(a,"-witness.json"))
    elif a.stage=="single":
        one=("--telemetry",*serving,"--arms",name+"+cross","--solo-decode","rgt",
             "--release-row-control","--pack-per-layer",*proof)
        yield launch("one",*one,"--rounds",12,"--verify-projection","fixed")
        yield launch("onenat",*one,"--limit",16,"--audit-dev","natural")
        yield tool("devpanel.py",path("nat"),artifact(a,"single.json"),"--single-copy",path("onenat"))
    elif a.stage=="lock":
        yield tool("study_protocol.py","lock",path("ab"),path("nat"),registry)
    elif a.stage in ("primary","independent"):
        held=a.stage=="independent"
        if held and not a.panel:
            raise ValueError("use --panel with an unused registered independent set")
        if not a.print_only:
            registration=json.loads(registry.read_text())
            reg=registration["identity"]
            if held:
                import hashlib
                digest=hashlib.sha256((a.panel/"panel.json").read_bytes()).hexdigest()
                if digest!=registration["independent"]:
                    raise ValueError("Wrong independent panel for this selection")
            expected=(reg["candidate"],reg["packed_decode"],reg["source"])
            repo=subprocess.check_output(["git","rev-parse","HEAD"],cwd=LAB,text=True).strip()
            if expected!=(name+"+cross",a.tail,repo):
                raise ValueError("Selected candidate, tail or source changed")
        stem="x" if held else "d"
        flags=("--panel",a.panel.resolve()) if held else ()
        order=("native","pair","bf16") if held else ("bf16","pair","native")
        for task in order:
            lock=("--selection-lock",registry) if product else ()
            control_lock=lock if held and serving else ()
            v=(*pairs,*lock,"natural") if task=="pair" else ("--telemetry",*control_lock,task)
            yield launch(stem+task,*flags,*v)
        yield tool("study_protocol.py","assess",registry,path(stem+"pair"),
                   path(stem+"bf16"),path(stem+"native"),artifact(a,stem+"-aggregate"))


def main():
    if not __debug__:
        raise RuntimeError("Run with assertions for device and development checks")
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=STAGES)
    for key in ("ref-src","reference","workspace","cases"):
        p.add_argument("--"+key,type=Path,required=True)
    p.add_argument("--inputs",type=Path,help="Only to reuse an audited S296 router capture")
    p.add_argument("--prefix",default="",help="Optional file prefix shared by all study stages")
    p.add_argument("--gpu",required=True)
    p.add_argument("--candidate",required=True,help="Prefill Down panel recipe without +cross")
    p.add_argument("--tail",type=int,default=64)
    from ffn_issue_live import OPTIONS_BY_KEY as gate_schedules
    from ffn_duet_live import OPTIONS_BY_KEY as down_schedules
    p.add_argument("--gate-schedule",choices=tuple(gate_schedules))
    p.add_argument("--encode-schedule",choices=("guarded",))
    p.add_argument("--external-restore",choices=("combined_four","direct_four","affine_mix_four","direct_mix_four"),
                   help="Include the selected standalone SwiGLU in the operator proof only")
    from ffn_budget import POLICIES
    p.add_argument("--wave-budget",choices=POLICIES[1:])
    p.add_argument("--down-schedule",choices=tuple(down_schedules),
                   help="Use the selected p_duet code in both timing and counter jobs")
    p.add_argument("--panel",type=Path,help="For the independent stage only")
    p.add_argument("--native-control",type=Path,
                   help="screen only: compare answers against the cached first 16 W8A8 requests, skip BF16")
    p.add_argument("--print-only",action="store_true")
    a=p.parse_args()
    if a.panel and a.stage!="independent":
        p.error("Do not use a held-out prompt in development")
    if not a.print_only:
        a.workspace.mkdir(mode=0o700,exist_ok=True)
        if a.workspace.stat().st_mode&0o077:
            p.error("Use a private workspace")
        (a.workspace/"jobs").mkdir(mode=0o700,exist_ok=True)
        if a.stage=="lock" and artifact(a,"selection.json").exists():
            p.error("Selection already sealed")
    for cmd in commands(a):
        print(shlex.join(cmd),flush=True)
        if not a.print_only:
            subprocess.run(cmd,check=True)


if __name__=="__main__":
    main()
