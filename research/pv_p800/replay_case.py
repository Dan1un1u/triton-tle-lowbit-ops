"""Pin one experiment. Use a new path for each build or physical board.

The per-run checkout is disposable but is NEVER cleaned automatically. Nothing
checks out a branch, edits a user worktree or moves a remote ref. Requires a
non-shallow clone of the research branch and the private handoff assets.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from evidence import FROZEN, STEM, SHORT, fixed, natural, ident
from check_proof import check

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
LAB=HERE.relative_to(REPO)
NATIVE=Path("src/lowbit_ops/backends/kunlun_p800/native")
BENCH=Path("benchmarks/kunlun_p800")
FROZEN_REV="7e43e38349001910135d9ce33f51a4cf93b82fda"
CORRECT_REV="6f64521b0919aac81f75de75ad15133308ab0321"
TRIAL_REV="37efb7a7e3779a02b6e635fff7bdf1b2a53ffb53"
STABLE_REV="07208f12fb325fae2540e8216237c8fcae407b4e"
DYNAMIC_REV="ba630841d0eb75f7e645e57a076f5f48d69d9b97"
AMORT_REV="59aceacec0da3912d7f572adcf5923bfb35e6a02"
WINDOW_REV="3c058c9870262dac7b8e711fd44e09513d2b9f6c"
RELEASE_REV="fdf0156125c01020673c79632ea0e03858d87d9f"
PACKED_REV="0c7a52402bebd929fd59949808a3f01154368b81"
ROBUST_REV="2f61fd476a1b6316383d7f66104e7b00c3bd9e34"
INGRESS_REV="d23877ea6dadfcbfe58d10d26b2896ec7184d766"
MERGE_REV="cd0f85bab90238913834b80cf12aadfae3889b6a"
PLANS={
    "guarded":(ROBUST_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 26 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "guarded5":(ROBUST_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 25 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "guarded6":(ROBUST_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 27 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "guarded-front":(ROBUST_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 28 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "guarded0":(ROBUST_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 24 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "front5":(ROBUST_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 21 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "release":(RELEASE_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 8 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 13 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "release0":(RELEASE_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 8 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 4 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "window3-fast":(PACKED_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 16 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "window5-fast":(PACKED_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 18 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "window0-fast":(PACKED_REV,"pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 24 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter"),
    "bf16":(FROZEN_REV,None),
    "w8a8":(FROZEN_REV,None),
    "frozen":(FROZEN_REV,None),
    "aa":(FROZEN_REV,None),
    "correct":(CORRECT_REV,None),
    "half":(CORRECT_REV,"fp --ew 1 --vs 2 --ps 3 --guard --bucket-repairs --early --evs 2 --eps 3 --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4"),
    "initial":(TRIAL_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 3 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 1 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2"),
    "floating":(STABLE_REV,"fp --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 2"),
    "disabled":(STABLE_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 8 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 4 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3"),
    "mixed":(STABLE_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 8 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 9 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3"),
    "amortized":(AMORT_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 8 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 13 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3"),
    "paired":(AMORT_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --grouped --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 14 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3"),
    "window":(WINDOW_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 16 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3"),
    "window5":(WINDOW_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 18 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3"),
    "dual":(DYNAMIC_REV,"pipeline --ew 1 --vs 2 --ps 4 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 0 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --local 1"),
}


for case,policy in (("joined",26), ("joined0",24), ("safe",29), ("safe-min",30), ("safe-layer",31)):
    PLANS[case]=(INGRESS_REV, PLANS["guarded"][1].replace("--policy 26",f"--policy {policy}")+" --ingress 3")


for variant,base in (("fusion","safe"),("fusion0","joined0")):
    PLANS[variant]=(MERGE_REV,PLANS[base][1]+" --merge-repairs")


ROW_REV="fe7390b4b1fb2f9c86cb8e0a1fe757c570b76c22"
for variant,base in (("targeted","fusion"),("targeted0","fusion0")):
    PLANS[variant]=(ROW_REV,PLANS[base][1]+" --targeted 8")


BOUND_REV="be83ce7059694d0aa792e2786679d34fcbf025c5"
for variant,base in (("bound","targeted"),("bound0","targeted0")):
    PLANS[variant]=(BOUND_REV,PLANS[base][1]+" --bind-rows")

SAT_REV="3a79895eb95d7df828e2b359183f05d8bc2c03b7"
PLANS["sat192"]=(SAT_REV,PLANS["bound"][1]+" --p-target 192")
REFIT_REV="ccc1e76e436351d79c6ce376268d1849fb2aaa87"
PLANS["refit192"]=(REFIT_REV, PLANS["sat192"][1].replace("--policy 29", "--policy 32"))

DRAIN_REV="aa4902d5442a62eea18a3304df37d546f94dc2e3"
for variant,base in (("drain","bound"),("drain0","bound0"),
                     ("drain192","sat192"),("drain-refit","refit192")):
    PLANS[variant]=(REFIT_REV if base=="refit192" else DRAIN_REV, PLANS[base][1]+" --drain stream")
GUARD_REV="8f3201824c3872539875dc684b1a91433d863241"
for variant,base in (("early-flags","drain"),("early-flags0","drain0")):
    PLANS[variant]=(GUARD_REV,PLANS[base][1]+" --guard-overlap")
# While a build is in development use --current; pin its commit at validation.
PLANS["prefix-stream"]=("589cc8582095d2be9d823a9b15bf7e0e3376c8a4", PLANS["early-flags"][1]+" --prefix-sample 2 --prefix-flow qom")
PLANS["prefix-count"]=("0b1e7822b30b304b58fbe2e339a8cf16c7c6efb5",PLANS["prefix-stream"][1]+" --decode-counts")
PLANS["prefix-live"]=("64447f1f54c03cf91f06dae7e0a57cce631012e3",PLANS["prefix-count"][1]+" --decode-live 1")
PLANS["prefix-live2"]=(None,PLANS["prefix-count"][1]+" --decode-live 2")
PLANS["prefix-live-pair"]=("e9e3e32bc5e45947a2a31a1b6e73108626d2829f",PLANS["prefix-count"][1]+" --decode-live 3")
PLANS["prefix-live-wide"]=("e9e3e32bc5e45947a2a31a1b6e73108626d2829f",PLANS["prefix-live-pair"][1]+" --region-tasks 64 --pipeline-qpack")
PLANS["prefix-live-io"]=("37d789f323e72741070052d312728bce6ee19cb6",PLANS["prefix-live-wide"][1]+" --prefix-io 7")
PLANS["prefix-live-local"]=(PLANS["prefix-live-io"][0],PLANS["prefix-live-wide"][1]+" --prefix-io 6")
# Identical matrix instruction stream and graph, empty integer windows.
PLANS["prefix-live-local0"]=(PLANS["prefix-live-local"][0],
    PLANS["prefix-live-local"][1].replace("--policy 29 ","--policy 24 "))
SPOT={"prefix-live-local","prefix-live-pair","prefix-live-wide","prefix-live-io","prefix-count","prefix-live","prefix-live2","prefix-stream","early-flags","early-flags0","safe","fusion","fusion0","targeted","targeted0","bound","bound0","sat192","refit192",
      "drain","drain0","drain192","drain-refit"}


def write(path,item):
    path.write_bytes((json.dumps(item,indent=2,allow_nan=False)+"\n").encode())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def git(path,*cmd):
    return subprocess.check_output(["git","-C",str(path),*cmd]).decode().strip()


def unique_record(root,case,revision,flags):
    wd=root/"source"
    rev=git(wd,"rev-parse","HEAD")
    assert rev==revision
    modified=git(wd,"diff","--name-only",revision).splitlines()
    actual={p:digest(wd/p) for p in modified}
    allowed={str(NATIVE/f) for f in ("p800_pv_config.hpp",STEM+".xpu",SHORT+".xpu")}
    if "--decode-live" in (flags or "").split():
        bridge=str(NATIVE.parent/"decode_pair_fp16_bridge_variants.xpu")
        assert bridge in actual
        allowed.add(bridge)
    tokens=(flags or "").split()
    if "--region-tasks" in tokens or "--pipeline-qpack" in tokens:
        sys.path.insert(0,str(HERE/"prefix_study"))
        from edge_plan import targets
        n=int(tokens[tokens.index("--region-tasks")+1]) if "--region-tasks" in tokens else 8
        changed={str(NATIVE.parent/f) for f in targets(n,"--pipeline-qpack" in tokens)}
        assert changed<=set(actual)
        allowed.update(changed)
    assert not set(actual)-allowed
    return dict(case=case,commit=rev,board=ident(os.environ["P800_UUID"]),
                options=flags,modified=actual)


def check_prepared_edges(trial,record):
    root=trial.parent/"source"
    files={}
    for name,checksum in record["modified"].items():
        tag=Path(name)
        if tag.name in ("p800_pv_config.hpp",STEM+".xpu",SHORT+".xpu"):
            continue
        if tag.parent==NATIVE.parent:
            target=trial/"shared/backends/kunlun_p800"/tag.name
        else:
            assert tag.parent in (NATIVE,NATIVE.parent/"prefill")
            target=trial/tag.name
        assert digest(target)==checksum==digest(root/tag),tag
        files[tag.name]=checksum
    return files


def trace_hooks(root, trial):
    """Use the current NVTX adapter in the disposable trace directory only."""
    hooks=trial/"apply_scope_profile.py"
    source=REPO/BENCH/"harness"/hooks.name
    worker=trial/"compact_live.py"
    before=digest(hooks)
    if "def _overlap_readback(" in worker.read_text():
        if before!=digest(source):
            shutil.copyfile(source,hooks)
        assert 'scope("FLAG_EARLY_ISSUE"' in hooks.read_text()
    write(root/"profile-instrumentation.json",dict(
        original=before,adapter=digest(hooks),worker_before=digest(worker),
        driver=git(REPO,"rev-parse","HEAD")))


def score_pairs(root,action,formal,cmd):
    """Use NumPy in the pinned offline image, with no XPU attached.

    Performance runs and statistical summaries are separate. The raw record
    remains reusable when a host without NumPy performed an earlier run.
    """
    assert action in ("crossover","factorial","factorialwarm")
    tool="factorial" if action=="factorialwarm" else action
    trial=root/"run"
    result=trial/"results"/(action+".json")
    dest=root/(action+".json")
    if not result.is_file() or dest.exists():
        raise SystemExit(f"Expected raw record {result} and unused summary path {dest}")
    with TemporaryDirectory(prefix="cpu-score-",dir=trial) as temp:
        code=Path(temp)
        for module in ("evidence","crossover_score","factorial_score"):
            shutil.copyfile(HERE/(module+".py"),code/(module+".py"))
        cmd("bash",HERE/"lab.sh","cpu",trial,code.name+"/"+tool+"_score.py",
            "results/"+result.name,code.name+"/report.json")
        data=(code/"report.json").read_bytes()
        report=json.loads(data)
        assert report["board"]==formal["board"]
        assert report.get("binary",report.get("k640"))==formal["k640"]
        assert report.get("source",report.get("source_sha"))==digest(result)
        with dest.open("xb") as out:
            out.write(data)


def run(root,name,action,revision,flags,official_repeats):
    wd=root/"source"
    trial=root/"run"
    bench=wd/BENCH
    official=name in {"bf16","w8a8"}
    arm=name if official else "portable"
    basic=name in {"frozen","aa","bf16","w8a8"}
    env=os.environ.copy()
    for k in ("PV_QA_CHECK","PV_CROSSOVER","PV_SHADOW","PV_CAPTURE","PV_DOMAINS","PV_DRIFT","P800_MOE_SCALE_AUDIT","PV_TOOLROOT"):
        env.pop(k,None)
    env.setdefault("P800_TIMEOUT_SECONDS","14400")
    def cmd(*args,**extra):
        print("+",*args,flush=True)
        subprocess.run([str(e) for e in args],cwd=wd,env={**env,**extra},check=True)
    def replay(*args):
        cmd("bash",bench/"replay.sh",*args)
    if action in ("prepare","all","profile"):
        # Never reuse a candidate build or a data directory.
        root.mkdir(parents=True,exist_ok=False)
        subprocess.run(["git","clone","--quiet","--no-hardlinks","--no-checkout",str(REPO),str(wd)],check=True)
        cmd("git","switch","--detach",revision)
        if name=="correct":
            for symbol in (STEM,SHORT):
                path=NATIVE/(symbol+".xpu")
                (wd/path).write_bytes(subprocess.check_output(["git","show",f"{FROZEN_REV}:{path}"],cwd=wd))
        if flags:
            cmd(sys.executable,"-B",LAB/"select_plan.py",*flags.split())
        write(root/"case.json",unique_record(root,name,revision,flags))
        if basic:
            replay("prepare",trial)
            if name=="aa":
                cmd("bash",bench/"build_native.sh",trial,STEM)
        else:
            extra=["px_sample_pipe"] if "--prefix-sample" in flags.split() else []
            cmd("bash",LAB/"lab.sh","prepare",trial,STEM,SHORT,*extra)
        if name in ("prefix-live-pair","prefix-live-wide","prefix-live-io","prefix-live-local","prefix-live-local0"):
            check_prepared_edges(trial,json.loads((root/"case.json").read_text()))
        if action=="prepare":
            return
    assert json.loads((root/"case.json").read_text())==unique_record(root,name,revision,flags)
    assert json.loads((trial/"replay-source.json").read_text())["commit"]==revision
    if name in ("prefix-live-pair","prefix-live-wide","prefix-live-io","prefix-live-local","prefix-live-local0"):
        check_prepared_edges(trial,json.loads((root/"case.json").read_text()))
    proof=root/"fixed.json"
    if action in ("all","fixed","profile"):
        assert not proof.exists() and not list((trial/"results").glob("*.json"))
        if official:
            replay(name,trial,str(official_repeats))
        else:
            if name!="frozen":
                cmd("bash",bench/"tail.sh","timing",trial)
            if action=="profile":
                assert not basic
                trace_hooks(root,trial)
                try:
                    replay("profile",trial)
                except subprocess.CalledProcessError:
                    # Old collectors can mistake a device name duplicated
                    # from a CPU marker for an extra range. Reanalyse only a
                    # completed, successful capture. Never mask a failed run.
                    label="split-decode-route-scope-profile"
                    status=trial/(label+".status")
                    if not status.is_file() or status.read_text().strip()!="0":
                        raise
                    raw=trial/"traces"/(label+".device.json")
                    if not raw.is_file() or not json.loads((trial/"results"/(label+".json")).read_bytes()).get("completed"):
                        raise
                    tools=REPO/BENCH/"harness"
                    cmd("python3","-B",tools/"collect_current_paired_phases.py","portable",raw,trial/"profile-phases.json")
                    scopes=subprocess.check_output(["python3","-B",tools/"summarize_current_host_scopes.py",raw],cwd=trial,env=env)
                    write(trial/"host-scopes.json",json.loads(scopes))
                return
            replay("custom",trial,"9")
        result={"formal":fixed(trial)} if official or name=="frozen" else check(trial)
        formal=result["formal"]
        if name in ("aa","frozen","correct"):
            assert formal["k640"]==FROZEN
        assert formal["board"]==ident(env["P800_UUID"])
        write(proof,result)
        print("FIXED",formal["medians"],flush=True)
    if action=="spot":
        # Independent untimed sample. Keep raw evaluation tensors on the
        # private host and never include them in the calibration datasets.
        assert name in SPOT and flags
        assert not proof.exists() and not list((trial/"results").glob("*.json"))
        from prepare_cases import check as check_dataset
        check_dataset(Path(env["PV_CASES"]))
        cmd("bash",bench/"tail.sh","timing",trial)
        tail=check(trial,require_model=False)
        cmd("bash",HERE/"natural.sh",trial,"portable","spot","0","64",PV_QA_CHECK="1")
        from qa_summary import validate
        validate(trial/"results"/"spot.json",tail["binary"],tail["board"])
        write(root/"untimed.json",tail)
        return
    data=json.loads(proof.read_bytes())
    formal=data["formal"]
    assert formal["board"]==ident(env["P800_UUID"])
    if not official:
        binary=trial/"long_variant"/(STEM+".xpubin")
        assert digest(binary)==formal["k640"]
        if "early_sha" in formal:
            assert digest(trial/(SHORT+".xpubin"))==formal["early_sha"]
    if action in ("factorial-score","factorialwarm-score","crossover-score"):
        score_pairs(root,action.split("-")[0],formal,cmd)
        return
    if action in ("boundary","all") and not basic and name!="correct":
        if not env.get("PV_PAGES_DIR"):
            raise SystemExit("PV_PAGES_DIR must contain the five unmodified page snapshots")
        # Use the corrected graph lifetime harness even for the first ablation.
        runner=trial/"review_boundary.py"
        shutil.copyfile(HERE/"boundary.py",runner)
        for extra in ([],["--tail","--layer","47"]):
            cmd("bash",LAB/"lab.sh","run",trial,runner.name,"--verify",*extra)
        write(root/"boundary.json",check(trial,True))
    if action=="stack":
        assert flags and (trial/"live-tensors/tail-layer-191.pt").is_file()
        shutil.copyfile(HERE/"verify_stack.py",trial/"verify_all.py")
        cmd("bash",HERE/"lab.sh","cpu",trial,"verify_all.py","--first","0","--last","192","--workers","1",
            P800_TIMEOUT_SECONDS="28800")
        cmd(sys.executable,"-B",HERE/"verify_stack.py","--merge",trial/"stack-0-of-1.json",
            "--out",root/"stack.json")
        stack=json.loads((root/"stack.json").read_bytes())
        assert stack["k640"]==formal["k640"] and stack["early"]==formal["early_sha"]
        return
    if action in ("natural","all","capture","shadow","crossover","factorial","factorialwarm"):
        if not env.get("PV_CASES"):
            raise SystemExit("PV_CASES must point to the separate T150 dataset and reference directory")
        from prepare_cases import check as check_dataset
        check_dataset(Path(env["PV_CASES"]))
        if action in ("factorial","factorialwarm"):
            if action=="factorialwarm":
                assert (root/"factorial.json").is_file()
            assert "--merge-repairs" in flags and "--policy 29 " in flags
            cmd("bash",HERE/"natural.sh",trial,arm,action,"0,1,2,3,4,5","16",PV_CROSSOVER="2")
            score_pairs(root,action,formal,cmd)
            return
        if action=="crossover":
            assert name in ("guarded", "joined", "safe", "fusion","targeted","bound","sat192","drain","drain192")
            cmd("bash",HERE/"natural.sh",trial,arm,"crossover","0,1,2,3,4,5","16",PV_CROSSOVER="1")
            score_pairs(root,action,formal,cmd)
            return
        if action=="shadow":
            assert name in ("amortized","mixed","window","window5","paired") or "--policy " in (flags or "")
            cmd("bash",HERE/"natural.sh",trial,arm,"shadow",PV_SHADOW="1")
            extra=[]
            if (trial/"results/natural.json").exists():
                extra.extend(["--timed",trial/"results/natural.json"])
            cmd(sys.executable,"-B",HERE/"shadow_report.py",trial/"results/shadow.json",root/"shadow.json",*extra)
            summary=json.loads((root/"shadow.json").read_bytes())
            assert summary["binary"]==formal["k640"]
            return
        if action=="capture":
            assert not basic
            cmd("bash",HERE/"natural.sh",trial,arm,"warmcheck","0","1",
                PV_DRIFT="calib",PV_CAPTURE=",".join(map(str,range(192))))
            return
        cmd("bash",HERE/"natural.sh",trial,arm,"natural")
        graded,_=natural(trial/"results/natural.json")
        assert formal["board"]==graded["board"] and formal["version"]==graded["version"]
        if not official:
            assert formal["k640"]==graded["k640"]
            assert formal.get("pv_dispatch")==graded.get("pv_dispatch")
        write(root/"natural.json",graded)
        print("NATURAL",graded["quality"],graded["means"])
    if action=="waves":
        assert not basic and name!="correct"
        cmd("bash",LAB/"inspect_pipeline.sh",trial,PV_TOOLROOT=str(HERE))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("name",choices=PLANS)
    p.add_argument("root",type=Path)
    p.add_argument("action",choices=("describe","prepare","fixed","boundary","natural","capture","stack","shadow","crossover","factorial","crossover-score","factorial-score","factorialwarm","factorialwarm-score","waves","profile","spot","all"))
    p.add_argument("--current",action="store_true",help="Substitute this checkout's committed research HEAD for a candidate. No uncommitted files.")
    p.add_argument("--official-repeats",type=int,choices=(5,9),default=9)
    a=p.parse_args()
    rev,flags=PLANS[a.name]
    if a.current:
        assert flags and not git(REPO,"status","--porcelain")
        rev=git(REPO,"rev-parse","HEAD")
    if not rev:
        raise SystemExit("Use --current for this unpinned development preset")
    assert git(REPO,"rev-parse",rev+"^{commit}")==rev
    if a.action=="spot" and a.name not in SPOT:
        raise SystemExit(f"Use spot with one of {sorted(SPOT)}")
    if a.action=="describe":
        print(json.dumps(dict(case=a.name,revision=rev,flags=flags),indent=2))
        return
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        raise SystemExit("Assertions required")
    if a.action in {"waves","profile","boundary","capture","stack","shadow","factorial","crossover","crossover-score","factorial-score","factorialwarm","factorialwarm-score"} and flags is None:
        raise SystemExit("Use a candidate configuration for this action")
    for var in ("P800_DEVICE","P800_UUID","P800_MODEL_DIR","P800_TAIL_FIXTURES","P800_FLAGTREE_DIR"):
        if not os.environ.get(var):
            raise SystemExit("Missing "+var)
    root=a.root.resolve()
    if REPO==root or REPO in root.parents:
        raise SystemExit("Place the private checkout outside the source repository")
    run(root,a.name,a.action,rev,flags,a.official_repeats)


if __name__=="__main__":
    main()
