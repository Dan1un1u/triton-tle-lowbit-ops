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
from panel_contract import ROW_DOWN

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
ARMS = ("n120", "gate", "joint", "float", "panel")
# First two layers are sensitive to V rounding and P quantization
# respectively. Subsequent changes concern only the recent V codes.
POLICIES = {
    "joint":JOINT,
    "protected":("1205/all/0","1213/all/1",*JOINT[2:]),
}
POLICIES["suffix"] = tuple(t.replace("1209/","1219/") for t in POLICIES["protected"])
POLICIES["conservative"] = (
    *(t.replace("44-47","44-45") for t in POLICIES["suffix"]),
    "1216/all/46-47",
)
POLICIES["selective"] = tuple(t.replace("1219/","1222/") for t in POLICIES["suffix"])
POLICIES["carry"] = tuple(t.replace("1222/","1229/") for t in POLICIES["selective"])
POLICIES["issue"] = tuple(t.replace("1229/","1246/") for t in POLICIES["carry"])
# Guard only the two repeat outliers; the original issue policy stays
# selectable. Row-local P255 uses an integer seed, not a floating PV.
POLICIES["guarded"] = tuple(
    t.replace("1205/all/0","1215/all/0").replace("1213/all/1","1213/all/1,42")
      .replace(",41-42,44-47",",41,44-47") for t in POLICIES["issue"])
# Classify the two sites in layer 43 before opening the independent set.
# Pass as explicit --sites when reproducing on a pre-alias source revision.
POLICIES["guard43"] = tuple(
    "1246/8192/43" if t == "1246/8192,24576,32768/43" else t
    for t in POLICIES["guarded"]
) + ("1215/24576,32768/43",)
PREP = ("capture", "compile", "op", "experts", "moe", "route", "pages", "mv")
STAGES = PREP + ("tail-probe", "bridge-shadow", "bridge-fixed", "bridge-natural", "bridge-live", "bridge-cohort", "hidden-shadow", "hidden-fixed", "hidden-natural", "norm-shadow", "router-watch", "fixed", "down-cross", "mix-cross", "rank-control", "qkv-cross", "panel-cross", "pv-cross", "fp-panel", "fp-sites", "p127-sites", "live", "cohort", "bf16", "native", "frozen", "v1119", "candidate", "score")


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", required=True, help="Idle render node on the BW1000 host")
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--cases", type=Path, required=True, help="Six original shards and pinned heldout inputs")
    ap.add_argument("--panel", type=Path, help="Optional sealed 384-item panel. Use only after selection.")
    ap.add_argument("--holdout-subdir", action="store_true",
                    help="Use the exact existing build and shadow receipts. Write natural arms under root/holdout.")
    ap.add_argument("--captures", type=Path, help="Reuse an existing private base and front/base pair")
    ap.add_argument("--moe-input", type=Path, help="Reuse the 1119 capture-experts fixture")
    ap.add_argument("--arm", choices=ARMS, required=True)
    policies=ap.add_mutually_exclusive_group()
    policies.add_argument("--policy",choices=POLICIES,help="Panel-only named Prefill policy")
    policies.add_argument("--sites",nargs="+",metavar="VARIANT/KEYS/LAYERS",
                          help="Explicit policy to validate and benchmark on the panel arm")
    ap.add_argument("--gate",choices=("p16n","pack_kn","pack4_kn"),
                    help="Prefill lowering on the identical 16x64 resident panel (panel arm only)")
    ap.add_argument("--down", choices=ROW_DOWN, help="Prefill-only row-major expert projection")
    ap.add_argument("--rank-gate",choices=(81,85,86,87),type=int,
                    help="Opt-in joint Decode TopK and Gate. Requires real final-step logits and shadow checks.")
    ap.add_argument("--matched-controls", action="store_true",
                    help="Compile and verify D189 in addition to the selected integer path")
    ap.add_argument("--page", choices=("broadcast_tail","serial","flip8"), default="broadcast_tail",
                    help="Parallel waves, serial pair, or D229 with alternating first page every eight pairs")
    from qkv_study import MODES
    ap.add_argument("--qkv-layout", choices=MODES, default="round",
                    help="Fused Prefill QKV producer. Decode always keeps the original path.")
    ap.add_argument("--o-rows",action="store_true",
                    help="Use row reciprocal correction for O and audit against the complete-division path")
    ap.add_argument("--bridge-o",action="store_true",help="Fuse Decode O only for audited bridge steps")
    ap.add_argument("--bridge-mix",action="store_true",
                    help="Fold the Prefill expert merge into the next RMSNorm on selected bridge arms after shadow capture")
    ap.add_argument("--epilogues",nargs="+",choices=("router","hidden","tail"),default=(),
                    help="Named graph changes for bridge-* steps only. Baselines stay unchanged.")
    ap.add_argument("--cohort-cases",nargs="+",type=int,choices=range(64))
    ap.add_argument("--cohort-layers",nargs="+",type=int,choices=range(48))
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
    if any({k,"bridge-"+k} <= set(steps) for k in ("live","cohort")):
        raise ValueError("Select one instrumentation path for each capture")
    if "cohort" in steps or "bridge-cohort" in steps:
        if a.arm!="panel" or a.panel:
            raise ValueError("Cohort checks use development inputs only")
        for v in (a.cohort_cases,a.cohort_layers):
            if not v or sorted(set(v))!=v:
                raise ValueError("Provide ordered, distinct development cases and layers")
    if "live" in steps and a.arm=="float":
        raise ValueError("Full integer-only PV error audit does not apply to the FP16 control")
    panel = a.arm=="panel"
    qkv=getattr(a,"qkv_layout","round")
    if qkv!="round" and not panel:
        raise ValueError("The per-role QKV audit needs the panel protocol")
    if "qkv-cross" in steps and qkv=="round":
        raise ValueError("Specify an alternative Prefill producer for qkv-cross")
    down = getattr(a, "down", None)
    if "down-cross" in steps and not down:
        raise ValueError("Supply an audited row-major --down for the Down crossover")
    if down and (not panel or a.gate != "pack4_kn" or
                 set(steps) & {"pv-cross", "panel-cross", "fp-panel", "qkv-cross"}):
        raise ValueError("Down must use the verified pack4_kn panel. Cross one factor at a time.")
    rank=getattr(a,"rank_gate",None)
    if rank and (not panel or "pv-cross" in steps or "panel-cross" in steps):
        raise ValueError("Joint Decode routing is a separate experiment on an audited Gate panel")
    mv_mode=str(rank or (53 if panel else 5))
    if not panel and (a.policy or a.sites or a.gate):
        raise ValueError("Custom numerical policies require the panel plan")
    exp = a.arm=="joint" or panel
    sites = a.sites or POLICIES[a.policy or ("conservative" if panel else "joint")]
    layer_variants = set()
    if exp:
        _, flat = make_sites(sites)
        layer_variants.update(flat)
    variant = "1175" if a.arm=="float" else "1153"
    ops = ["1119", "1153"]
    if variant=="1175":
        ops.append(variant)
    if exp:
        ops.extend(["1175", "1176", "1184", "1202", "1203", "1209"])
        ops.extend(sorted(set(map(str,layer_variants)).difference(ops)))
    if 1246 in layer_variants:
        ops.extend(str(v) for v in (1229,1238,1245,1247,1248) if str(v) not in ops)
    if a.matched_controls:
        if not panel or len({1229,1246}&layer_variants)!=1 or a.page not in ("serial","flip8") or a.gate not in ("pack4_kn","pack_kn"):
            raise ValueError("Use --arm panel --gate pack4_kn --page serial --policy carry or issue for PV controls")
        if "pv-cross" in steps and 1229 not in layer_variants:
            raise ValueError("The original 12-arm study requires --policy carry")
        ops.extend(str(v) for v in range(1230,1236) if str(v) not in ops)
    elif set(steps)&{"pv-cross","fp-panel","fp-sites","p127-sites"}:
        raise ValueError("The float counterfactual must use --matched-controls during preparation and evaluation")
    top=max(map(int,ops))
    if a.matched_controls and 1236<=top<1245:
        raise ValueError("Natural PV controls require family D189 or A195")
    family=195 if top>=1245 else 191 if top>=1236 else 189 if top>=1230 else 183 if top>=1226 else 174 if top>=1221 else 162 if panel else 143
    gate=a.gate or "p16n"
    calls, outputs = [], []
    py = [sys.executable, "-B"]

    def emit(*args):
        calls.append([str(x) for x in args])

    output = root
    if getattr(a,"holdout_subdir",False):
        if not a.panel or not set(steps).issubset({"bf16","native","frozen","v1119","candidate","bridge-natural","score"}):
            raise ValueError("Only natural arms on an explicitly sealed panel can use the holdout directory")
        output = root / "holdout"
        if output.is_symlink():
            raise ValueError("Use a private holdout directory within the run")

    def reserve(name):
        dest = output / name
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
    if qkv!="round":
        arm += ["--qkv-layout",qkv]
    model = [*arm, "--decode-route","key"]
    if panel:
        model[model.index("--dataflow")+1]="1153/256/"+gate+("/"+down if down else "")
    if "qkv-cross" in steps and qkv=="dpp16" and not getattr(a,"o_rows",False):
        raise ValueError("DPP16 crossover requires identical O output correction")
    if getattr(a,"o_rows",False):
        if not panel or ("qkv-cross" in steps and qkv!="dpp16") or "fp-panel" in steps:
            raise ValueError("O correction needs panel proofs. Use a separate build for producer crossover.")
        model += ["--o-rows"]
    active = [*model]
    if exp:
        active += ["--prefill-map", *sites]
    paging = [*traced, "--page-op", root/"pages"]
    projection = [*paging, "--mv-op",root/"dot"]
    if not panel:
        projection += ["--page-proof",root/"shadow"]
    if with_gate:
        model += ["--decode-pages",a.page]
        active += ["--decode-pages",a.page,"--mv-gate",mv_mode]
        traced = [*projection,"--mv-proof",root/"mvshadow"]
        if panel:
            traced += ["--page-proof",root/"mvshadow"]
    extras=list(getattr(a,"epilogues",()))
    bridges={s for s in steps if s.startswith("bridge-")}
    if a.bridge_o and not (bridges and {"router","tail"} & set(extras)):
        raise ValueError("Direct O needs a Decode bridge with router or tail")
    if a.bridge_mix and not (bridges & {"bridge-fixed","bridge-natural","bridge-cohort","bridge-live"} and {"router","tail"} & set(extras)):
        raise ValueError("The cross-layer overlay requires a timed bridge with router or tail")
    if bool(bridges)!=bool(extras) or len(extras)!=len(set(extras)):
        raise ValueError("Name each Decode epilogue once and only with bridge steps")
    if bridges and (not panel or not a.o_rows or mv_mode!="87" or not exp):
        raise ValueError("A bridge requires the audited panel, prefill map, O rows, and ranked Gate mode 87")
    cases_args = ["--inputs",cases]
    if a.panel:
        cases_args += ["--panel",a.panel.resolve()]

    for step in steps:
        if step=="capture":
            outputs.extend([captures/"base", captures/"front"])
            run("capture", "--capture-to",captures/"base","capture")
            run("front", "--inputs",cases,"--capture-to",captures/"front","capture","--combined","--front")
        elif step=="compile":
            build("build", [], "compile", f"-DPV_FAMILY={family}")
            if with_gate:
                build("pbuild", ["--pages"], "page-build")
                build("mvbuild", ["--mv"], "mv-build",*(["-DBW_ROUTE_DIAG"] if rank else []))
        elif step=="op":
            run("op","--compiled",root/"build","--inputs",captures/"base","--first-inputs",captures/"front/base",
                "op", *KEYS, "--variants", *ops, "--verify", "--dtypes","fp16","bf16","--rounds","21","--extras")
        elif step=="experts":
            run("experts",*tested,"model",*KEYS,"--variant","1119","--rounds","1","--solo","--capture-experts")
        elif step=="moe":
            run("moe","--inputs",moe,"moe","--variants","control","square","mix256","square_mix",
                *(["p16n","p16n_mix"] if panel else []),
                *([gate,gate+"_mix"] if panel and gate!="p16n" else []),
                *([down,down+"_mix"] if down else []),
                "--rounds","13","--burst","2")
        elif step=="route":
            run("route",*verified,"model",*arm,"--decode-route","trace","--rounds","1","--solo",
                *(["--capture-mv"] if with_gate else []))
        elif step=="pages":
            run("pages","--compiled",root/"pbuild","--inputs",captures/"base","pages",
                "--rounds","27","--burst","7","--arms","baseline","pack2","broadcast","broadcast_tail",
                *(["serial","flip8"] if a.page=="flip8" else ["serial"] if a.page=="serial" else []))
            if not panel:
                run("shadow", *paging, "model", *model, "--rounds","1","--solo","--page-shadow")
        elif step=="mv":
            run("dot","--compiled",root/"mvbuild","--inputs",root/"route/gemv-input","gemv",
                "--rounds","31","--burst","6","--modes","1","2","5","6","7","--fused","11","12","21","22","24","31","32","34",
                *(["--panels","53","81","85","86","87"] if rank else ["--panels","53"] if panel else []))
            run("mvshadow",*projection,"model",*model,"--rounds","1","--solo","--mv-shadow","--mv-o","12",
                "--mv-gate",mv_mode,*(["--page-shadow"] if panel else []))
        elif step=="tail-probe":
            run("tail-build","tail-build")
            emit(*py,HERE/"linked_isa.py","--tail",root/"tail-build",reserve("tail.json"))
            run("tail-probe","--inputs",root/"route/gemv-input","--first-inputs",moe,
                "--compiled",root/"tail-build","tail-wave")
        elif step.startswith("bridge-"):
            labels={"router":"--norm-router","hidden":"--hidden-qkv","tail":"--wave-tail"}
            flags=[labels[k] for k in extras]
            if a.bridge_o:
                flags.append("--o-direct")
            if a.bridge_mix and step!="bridge-shadow":
                flags.append("--mix-norm")
            bound=projection+(["--tail-op",root/"tail-probe"] if "tail" in extras else [])
            trace=[*bound,"--mv-proof",root/"bridge-shadow","--page-proof",root/"bridge-shadow"]
            if step=="bridge-shadow":
                run(step,*bound,"model",*active,"--rounds","1","--solo","--mv-shadow","--page-shadow",*flags)
            elif step=="bridge-fixed":
                run(step,*trace,"model",*active,"--rounds","16","--solo","--timeline",*flags)
            elif step=="bridge-natural":
                run(step,*cases_args,*trace,"stage",*active,*flags)
            elif step=="bridge-live":
                snap=reserve("snapshot")
                run("live","--capture-to",snap,*trace,"model",*active,*flags,"--rounds","1","--solo",
                    "--snapshot-layers","all","--snapshot-case","-1")
                run("live-check","--inputs",snap,"livecheck")
            elif step=="bridge-cohort":
                snap=reserve("cohort-snapshots")
                run("cohort","--inputs",cases,"--capture-to",snap,*trace,"model",*active,*flags,
                    "--rounds","1","--solo","--snapshot-layers",",".join(map(str,a.cohort_layers)),
                    "--snapshot-cohort",",".join(map(str,a.cohort_cases)))
                run("cohort-check","--inputs",snap,"livecheck","--cohort",*map(str,a.cohort_cases))
        elif step in ("hidden-shadow","hidden-fixed","hidden-natural"):
            if not panel or not rank or not a.o_rows:
                raise ValueError("D259 requires the ranked panel and verified O encoding")
            if step=="hidden-shadow":
                run(step,*projection,"model",*active,"--rounds","1","--solo","--mv-shadow",
                    "--page-shadow","--hidden-qkv")
            elif step=="hidden-natural":
                run(step,*cases_args,*projection,"--mv-proof",root/"hidden-shadow","--page-proof",root/"hidden-shadow",
                    "stage",*active,"--hidden-qkv")
            else:
                run(step,*projection,"--mv-proof",root/"hidden-shadow","--page-proof",root/"hidden-shadow",
                    "model",*active,"--rounds","16","--solo","--timeline","--hidden-qkv")
        elif step=="router-watch":
            if not panel or not a.o_rows or mv_mode!="87" or not exp or a.panel or a.holdout_subdir:
                raise ValueError("Route observation is restricted to the original development requests")
            run(step,*cases_args,*traced,"stage",*active,"--router-watch")
        elif step=="norm-shadow":
            if not panel or not rank or not a.o_rows:
                raise ValueError("Norm trace requires a panel, O encoder and rank-gate")
            run(step,*projection,"model",*active,"--rounds","1","--solo","--mv-shadow",
                "--page-shadow","--norm-shadow")
        elif step=="fixed":
            run("fixed",*traced,"model",*active,"--rounds","16","--solo","--timeline")
        elif step in ("down-cross","mix-cross"):
            run(step,*traced,"model",*active,"--rounds","24","--solo","--"+step)
        elif step=="qkv-cross":
            run(step,*traced,"model",*active,"--rounds","24","--solo","--qkv-cross")
        elif step=="pv-cross":
            run(step,*traced,"model",*active,"--rounds","24","--solo","--pv-cross")
        elif step=="fp-panel":
            # A full FP16 panel changes the top-level variant. Never
            # present a 1153 page or GEMV shadow as proof for 1232.
            fp=["--variant","1232",*KEYS,"--dataflow","1232/256/"+gate,
                "--producer","both","--decode-route","key","--decode-pages",a.page,
                "--mv-gate",mv_mode]
            if qkv!="round":
                fp += ["--qkv-layout",qkv]
            run("fp-shadow",*projection,"model",*fp,"--rounds","1","--solo",
                "--mv-shadow","--page-shadow")
            run(step,*cases_args,*projection,"--mv-proof",root/"fp-shadow",
                "--page-proof",root/"fp-shadow","stage",*fp)
        elif step in ("fp-sites","p127-sites"):
            # Preserve the effective map at all non-treatment sites. The
            # 1232/1233 pair shares the bounded exp, denominator and LDS
            # budget. FP16 cannot reuse the integer register packer.
            hot = "1246" if 1246 in layer_variants else "1229"
            target = "1232" if step=="fp-sites" else "1233"
            counter = [t.replace(hot+"/",target+"/",1) if t.startswith(hot+"/") else t for t in sites]
            make_sites(counter)
            run(step,*cases_args,*traced,"stage",*model,"--mv-gate",mv_mode,"--prefill-map",*counter)
        elif step=="rank-control":
            if not rank:
                raise ValueError("Use a ranked panel build for paired comparison")
            run("control-shadow",*projection,"model",*model,"--rounds","1","--solo",
                "--mv-shadow","--mv-gate","53","--page-shadow")
            control=active.copy()
            control[control.index("--mv-gate")+1]="53"
            run("control-fixed",*projection,"--mv-proof",root/"control-shadow",
                "--page-proof",root/"control-shadow","model",*control,"--rounds","16","--solo","--timeline")
        elif step=="panel-cross":
            if not panel or a.page!="serial" or gate not in ("pack4_kn","pack_kn"):
                raise ValueError("Panel crossover requires --arm panel, direct --gate and --page serial")
            run(step,*traced,"model",*active,"--rounds","14","--solo","--panel-cross")
        elif step=="cohort":
            snap=reserve("cohort-snapshots")
            run("cohort","--inputs",cases,"--capture-to",snap,*traced,"model",*active,
                "--rounds","1","--solo","--snapshot-layers",",".join(map(str,a.cohort_layers)),
                "--snapshot-cohort",",".join(map(str,a.cohort_cases)))
            run("cohort-check","--inputs",snap,"livecheck","--cohort",*map(str,a.cohort_cases))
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
                 *(f"{name}={output/name/'requests.json'}" for name in tags))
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
    if {"prepare","capture","router-watch","cohort","bridge-cohort","candidate","bridge-natural","hidden-natural","v1119","bf16","native","frozen","fp-panel","fp-sites","p127-sites"} & set(args.steps):
        check_cases(args.cases, "capture" in args.steps or ("prepare" in args.steps and not args.captures), True)
    args.root.mkdir(exist_ok=True,parents=True)
    if args.holdout_subdir:
        (args.root/"holdout").mkdir(exist_ok=True)
    for cmd in calls:
        print(shlex.join(cmd),flush=True)
        subprocess.run(cmd, cwd=HERE, check=True, env=env)


if __name__=="__main__":
    main()
