"""Recreate the BW1000 next experiments in new private output directories.

Every command goes through the same runner as the individual ablations.
GPU selection, case locations and paths are supplied by the operator.
Nothing is executed with --plan. No experiment folder is overwritten.
"""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

from runner import HERE, ROOT, check_cases
from prefill_rules import plan as make_sites

KEYS = ("--keys", "8192", "16384", "24576", "32768")
JOINT = (
    "1202/all/0",
    "1203/all/1",
    "1209/all/2,4,6-7,9-15,17-19,21,24-27,29-31,34-39,41-42,44-47",
    "1184/8192/22",
    "1209/16384,24576,32768/22",
    "1184/8192,16384/23,33",
    "1209/24576,32768/23,33",
    "1184/16384/43",
    "1209/8192,24576,32768/43",
)
ARMS = ("n120", "gate", "joint", "float")
PREP = ("capture", "compile", "op", "experts", "moe", "route", "pages", "mv")
STAGES = PREP + ("fixed", "live", "bf16", "native", "frozen", "v1119", "candidate", "score")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True, help="Idle render node on the BW1000 host")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True, help="Six original shards and pinned heldout inputs")
    ap.add_argument("--panel", type=Path, help="Optional sealed 384-item panel. Use only after selection.")
    ap.add_argument("--captures", type=Path, help="Reuse an existing private base and front/base pair")
    ap.add_argument("--moe-input", type=Path, help="Reuse the 1119 capture-experts fixture")
    ap.add_argument("--arm", choices=ARMS, required=True)
    ap.add_argument("--page", choices=("broadcast_tail","serial"), default="broadcast_tail",
                    help="Two parallel waves or the D147 one-wave implementation")
    ap.add_argument("--steps", nargs="+", choices=STAGES+("prepare",), required=True)
    ap.add_argument("--plan", action="store_true")
    return ap


def design(a):
    root = a.root.resolve()
    cases = a.cases.resolve()
    captures = (a.captures or root / "captures").resolve()
    moe = (a.moe_input or root / "experts/moe-input").resolve()
    for d in [root, captures, cases, moe] + ([a.panel.resolve()] if a.panel else []):
        if d == ROOT or ROOT in d.parents:
            raise ValueError("Keep measurements, weights and private captures outside the repository")
    with_gate = a.arm != "n120"
    if not with_gate and a.page!="broadcast_tail":
        raise ValueError("N120 keeps the frozen Decode page kernel")
    pre = [step for step in PREP if not (
        (step == "capture" and a.captures) or (step == "experts" and a.moe_input)
        or (step in ("pages","mv") and not with_gate))]
    steps = [s for token in a.steps for s in (pre if token=="prepare" else [token])]
    if len(steps)!=len(set(steps)) or not set(steps).issubset(set(pre)|set(STAGES[len(PREP):])):
        raise ValueError("Repeated step or incompatible with the inputs supplied")
    if "live" in steps and a.arm=="float":
        raise ValueError("Full integer-only PV error audit does not apply to the FP16 control")
    exp = a.arm=="joint"
    if exp:
        make_sites(JOINT)
    variant = "1175" if a.arm=="float" else "1153"
    ops = ["1119", "1153"]
    if variant=="1175":
        ops.append(variant)
    if exp:
        ops.extend(["1175", "1176", "1184", "1202", "1203", "1209"])
    calls, outputs = [], []
    py = [sys.executable, "-B"]

    def emit(*args):
        calls.append([str(x) for x in args])

    def reserve(name):
        dest = root / name
        outputs.append(dest)
        return dest

    def run(name, *args):
        emit(*py, HERE/"runner.py", "--gpu", a.gpu, "--out", reserve(name), *args)

    def build(name, flag, action, *extra):
        run(name, action, *extra)
        emit(*py, HERE/"linked_isa.py", *flag, root/name, reserve(name+".json"))

    tested = ["--verified", root/"op"]
    verified = [*tested, "--moe-proof", root/"moe"]
    traced = [*verified, "--route-proof", root/"route"]
    arm = ["--variant",variant,*KEYS, "--dataflow",variant+"/256/square","--producer","both"]
    model = [*arm, "--decode-route","key"]
    active = [*model]
    if exp:
        active += ["--prefill-map", *JOINT]
    paging = [*traced, "--page-op", root/"pages"]
    projection = [*paging, "--page-proof",root/"shadow","--mv-op",root/"dot"]
    if with_gate:
        model += ["--decode-pages",a.page]
        active += ["--decode-pages",a.page,"--mv-gate","5"]
        traced = [*projection,"--mv-proof",root/"mvshadow"]
    cases_args = ["--inputs",cases]
    if a.panel:
        cases_args += ["--panel",a.panel.resolve()]

    for step in steps:
        if step=="capture":
            outputs.extend([captures/"base", captures/"front"])
            run("capture", "--capture-to",captures/"base","capture")
            run("front", "--inputs",cases,"--capture-to",captures/"front","capture","--combined","--front")
        elif step=="compile":
            build("build", [], "compile", "-DPV_FAMILY=143")
            if with_gate:
                build("pbuild", ["--pages"], "page-build")
                build("mvbuild", ["--mv"], "mv-build")
        elif step=="op":
            run("op","--compiled",root/"build","--inputs",captures/"base","--first-inputs",captures/"front/base",
                "op", *KEYS, "--variants", *ops, "--verify", "--dtypes","fp16","bf16","--rounds","21","--extras")
        elif step=="experts":
            run("experts",*tested,"model",*KEYS,"--variant","1119","--rounds","1","--solo","--capture-experts")
        elif step=="moe":
            run("moe","--inputs",moe,"moe","--variants","control","square","mix256","square_mix",
                "--rounds","13","--burst","2")
        elif step=="route":
            run("route",*verified,"model",*arm,"--decode-route","trace","--rounds","1","--solo",
                *(["--capture-mv"] if with_gate else []))
        elif step=="pages":
            run("pages","--compiled",root/"pbuild","--inputs",captures/"base","pages",
                "--rounds","27","--burst","7","--arms","baseline","pack2","broadcast","broadcast_tail",
                *(["serial"] if a.page=="serial" else []))
            run("shadow", *paging, "model", *model, "--rounds","1","--solo","--page-shadow")
        elif step=="mv":
            run("dot","--compiled",root/"mvbuild","--inputs",root/"route/gemv-input","gemv",
                "--rounds","31","--burst","6","--modes","1","2","5","6","7","--fused","11","12","21","22","24","31","32","34")
            run("mvshadow",*projection,"model",*model,"--rounds","1","--solo","--mv-shadow","--mv-o","12","--mv-gate","5")
        elif step=="fixed":
            run("fixed",*traced,"model",*active,"--rounds","16","--solo","--timeline")
        elif step=="live":
            snap = reserve("snapshot")
            run("live","--capture-to",snap,*traced,"model",*active,"--rounds","1","--solo",
                "--snapshot-layers","all","--snapshot-case","-1")
            run("live-check","--inputs",snap,"livecheck")
        elif step in ("bf16","native","frozen"):
            run(step,*cases_args,step,"--natural")
        elif step=="v1119":
            run(step,*cases_args,*tested,"stage","--variant","1119",*KEYS)
        elif step=="candidate":
            run(step,*cases_args,*traced,"stage",*active)
        elif step=="score":
            tags = ["bf16","native","frozen","v1119","candidate"]
            emit(*py,HERE/"next_stage.py",reserve("summary"),
                 *(f"{name}={root/name/'requests.json'}" for name in tags))
    return calls, outputs


def main():
    args = parser().parse_args()
    calls, paths = design(args)
    if args.plan:
        for cmd in calls:
            print(shlex.join(cmd))
        return
    if not __debug__:
        raise RuntimeError("Assertions have to be enabled")
    for path in paths:
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
    os.umask(0o077)
    env = dict(os.environ)
    for key in ("BW1000_ATTENTION_BUILD","BW1000_ATTENTION_FROM","PYTHONOPTIMIZE"):
        env.pop(key,None)
    if {"prepare","capture","candidate","v1119","bf16","native","frozen"} & set(args.steps):
        check_cases(args.cases, "capture" in args.steps or ("prepare" in args.steps and not args.captures), True)
    args.root.mkdir(exist_ok=True,parents=True)
    for cmd in calls:
        print(shlex.join(cmd),flush=True)
        subprocess.run(cmd, cwd=HERE, check=True, env=env)


if __name__=="__main__":
    main()
