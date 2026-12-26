"""One natural 32K request with device trace and host ranges, never for scoring or formal latency.

Use a fresh replay_case prepare directory. Keep the stock warm-up, graph
setup and all dispatch assertions. Trace shard 0 index 0 only, so separate
executions use exactly the same source and shape without choosing a fast
example. The official fixed trajectory seldom triggers the sparse repair.
"""
from argparse import ArgumentParser
from pathlib import Path
import os
import subprocess
import sys

from check_proof import check
from evidence import dispatch_sample,ident,read,validate_history,verify_options
from natural_stage import generate,modify
from prepare_cases import check as verify_inputs
from replay_case import unique_record,PLANS,BENCH,write,digest,STEM


def mark(trial):
    path=trial/"natural_model.py"
    src=modify(path.read_text(),"    def paired_sample(index):","    live_trace = False\n    def paired_sample(index):")
    src=modify(src,'assert rpc(engine,"prepare_timeline",False) == [0]',
                   'assert rpc(engine,"prepare_timeline",live_trace) == [0]')
    src=modify(src,"            nonlocal prompt\n            prompt = p",
               "            nonlocal prompt, live_trace\n            live_trace = index>=0\n            prompt = p")
    compile(src,str(path),"exec")
    path.write_text(src)
    driver=trial/"natural_run.py"
    src=modify(driver.read_text(),'result.update(unique_tokens=',
               'result.update(phase_event_ms=row["phase_event_ms"],projection_arm=row["projection_arm"],unique_tokens=')
    compile(src,str(driver),"exec")
    driver.write_text(src)


def arm_script(bench):
    src=(bench/"run_arm.sh").read_text()
    src=modify(src,'here=$(cd "$(dirname "$0")" && pwd)','here=$PV_BENCH')
    src=modify(src,'-v "$P800_MODEL_DIR:/models:ro"','-v "$PV_CASES:/cases:ro" -v "$P800_MODEL_DIR:/models:ro"')
    return modify(src,"/probe/model_timeline.py","/probe/natural_model.py")


def collect(trial):
    tools=Path(__file__).resolve().parents[2]/BENCH/"harness"
    raw=trial/"traces/natural-profile.device.json"
    assert raw.is_file() and raw.stat().st_size>0
    assert (trial/"natural-profile.status").read_text().strip()=="0"
    subprocess.run([sys.executable,"-B",tools/"collect_current_paired_phases.py","portable",
                    raw,trial/"profile-phases.json"],cwd=trial,check=True)
    scopes=subprocess.check_output([sys.executable,"-B",tools/"summarize_current_host_scopes.py",raw],cwd=trial)
    (trial/"host-scopes.json").write_bytes(scopes)


def run(root):
    if not __debug__ or os.environ.get("PYTHONOPTIMIZE"):
        raise RuntimeError("Assertions required")
    meta=read(root/"case.json")
    name=meta["case"]
    assert name in ("targeted","targeted0","fusion","fusion0","bound","bound0")
    revision,flags=PLANS[name]
    assert meta==unique_record(root,name,revision,flags)
    cases=Path(os.environ["PV_CASES"]).resolve()
    verify_inputs(cases)
    wd=root/"source"
    trial=root/"run"
    bench=wd/BENCH
    assert not list((trial/"results").glob("*")) and not (trial/"profile-only").exists()
    assert read(trial/"replay-source.json")["commit"]==revision
    env=os.environ.copy()
    for k in ("PV_QA_CHECK","PV_CROSSOVER","PV_SHADOW","PV_CAPTURE","PV_DOMAINS","PV_DRIFT","P800_MOE_SCALE_AUDIT"):
        if env.get(k):
            raise ValueError(f"Unset {k}")
    env.update(PV_BENCH=str(bench),P800_TIMEOUT_SECONDS="3600")
    def call(*argv):
        subprocess.run(list(map(str,argv)),check=True,cwd=trial,env=env)
    call("bash",bench/"tail.sh","timing",trial)
    proof=check(trial,require_model=False)
    assert proof["board"]==ident(os.environ["P800_UUID"])
    assert proof["binary"]==digest(trial/"long_variant"/(STEM+".xpubin"))
    write(root/"untimed.json",proof)
    call(sys.executable,"-B",bench/"stage.py","--check",trial)
    call(sys.executable,"-B",bench/"check_attention.py","before-model")
    (trial/"profile-only").touch(exist_ok=False)
    generate(trial,"portable",cases/"ref",[0],1)
    mark(trial)
    call(sys.executable,"-B",trial/"apply_scope_profile.py")
    runner=trial/"natural-profile.sh"
    runner.write_text(arm_script(bench))
    label="natural-profile"
    with (trial/(label+".log")).open("xb") as log:
        p=subprocess.run(["bash",runner,trial,"portable",label,"1","profile"],cwd=trial,
                         env=env,stdout=log,stderr=subprocess.STDOUT)
    (trial/(label+".status")).write_text(str(p.returncode)+"\n")
    p.check_returncode()
    m=read(trial/"results"/(label+".json"))
    assert verify_options(m)==proof["board"] and m["natural"] and m["completed"]
    row,=m["samples"]
    assert row["index"]==row["shard"]==0 and row["projection_arm"]=="candidate"
    validate_history(row,proof["binary"])
    assert row["graph_replays"]==127 and row["qk_calls"]==192 and len(row["phase_event_ms"])==5
    assert dispatch_sample(row)["policy"]==(24 if name.endswith("0") else 29)
    collect(trial)
    print("TRACE_NATURAL",name,row.get("repair_targeted"),flush=True)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--collect-only",action="store_true")
    args=parser.parse_args()
    if args.collect_only:
        collect(args.directory.resolve()/"run")
    else:
        run(args.directory.resolve())
