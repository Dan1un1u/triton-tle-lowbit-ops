"""Recompute a real 32K graph request from captured quantized inputs on CPU.

No shared implementation with the benchmarked AIC/AIV code. Reuse the B
PyTorch math and both *observed* fallback masks. All rows and heads count,
including recomputation. Report both same-contract error and C8 drift.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / "protected910c"))
BANDS = (16384,24576,32768)


def inputs(path):
    f = path / "c8-result.json"
    report = json.loads(f.read_bytes())
    assert report["retrieval_completed"] and len(report["retrieval"]) == 1
    cfg = report["pv"]
    assert cfg["fusion_capture"] and cfg["all_documents"] and cfg["shadow_guard"]
    if "fixed_kv" in cfg:
        assert report["kv_install"] == report["kv_after"]
    assert len(report["retrieval"][0]["order"]) == 2
    return cfg


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def configure(nthreads, workers):
    global torch, contract
    import torch
    import contract
    import multiprocessing as mp
    cpus = sorted(os.sched_getaffinity(0))
    width = len(cpus) // workers
    at = ((mp.current_process()._identity[-1]-1) % workers)*width
    assert width >= nthreads
    os.sched_setaffinity(0,cpus[at:at+nthreads])
    torch.set_num_interop_threads(1)
    torch.set_num_threads(nthreads)
    torch.set_grad_enabled(False)


def error(x, y):
    d = (x-y).square().sum(dtype=torch.float64).item()
    n = y.square().sum(dtype=torch.float64).item()
    assert math.isfinite(d+n) and n>0
    return {"l2":math.sqrt(d/n), "error_sq":d, "reference_sq":n}


def evaluate(args):
    data, cfg, rank, lid, ctx = args
    folder = data / f"pv-r{rank}"
    record = read(folder / f"observed-{lid}-{ctx}.pt")
    assert (record["rank"], record["layer"], record["context"]) == (rank,lid,ctx)
    wide = ctx==16384 or cfg.get("fusion_policy", {}).get("fp16_scores",False)
    full_fp = lid in cfg["float_layers"] or (wide and cfg["float_mid"])
    arm = ("control" if full_fp else "pv") + ("16" if wide else "")
    binary = cfg[("inner_" if full_fp else "") + ("mid_sha" if wide else "sha")]
    variant = None
    if "fusion_policy" in cfg:
        import layer_plan
        arm = layer_plan.select(cfg,"guard",lid,ctx)
        binary = layer_plan.proof(cfg,"guard",lid,ctx)
        full_fp = arm.startswith("control")
        if arm.startswith("mix"):
            variant = cfg["fusion_policy"]["series"][str(ctx)]["recipe"]
    assert record["arm"] == arm and record["binary"] == binary
    row = read(folder/f"rows-{lid}-{ctx}.pt")
    cache = read(folder/f"cache-{lid}.pt")
    observed = record["observed"].float().reshape(8192,16,128)
    c8 = row["bf"].float().reshape_as(observed)
    q = row["qc"].reshape_as(observed)
    assert q.dtype == torch.int8
    qs_all = row["qs"].reshape(8192,16)
    actual = record["fallback"].view(8,128).T.repeat_interleave(64,0).repeat_interleave(2,1)
    frozen = record["c8_fallback"].view(8,128).T.repeat_interleave(64,0).repeat_interleave(2,1)
    raw = read(folder/f"value-{lid}.pt")
    expected = torch.empty_like(observed)
    keys = torch.arange(ctx)
    for g in (0,1):
        def unpack(key):
            return cache[key][:ctx//512,g].permute(0,2,1,3).contiguous().view(ctx,128).float()
        k, v = unpack("k"), unpack("v")
        s = cache["sv"][g].float()
        assert torch.isfinite(s).all() and (s>0).all()
        assert ((raw[:ctx,g].float()/s).round().clamp(-127,127)==v).all()
        for head in range(g*8,g*8+8):
            for lo in range(0,8192,256):
                sel = slice(lo,lo+256)
                idx = torch.arange(lo,lo+256)
                size = (ctx-8192+lo+511+256)//512*512
                dot = q[sel,head].float().contiguous() @ k[:size].T
                qs = qs_all[sel,head].float().contiguous()
                x = contract.score_reference(dot,qs[:,None],wide)
                x.masked_fill_(keys[None,:size] > ctx-8192+idx[:,None],-torch.inf)
                fast = ~actual[sel,head]
                out = torch.empty((256,128))
                if fast.any():
                    z = contract.affine_input(dot[fast],qs[fast],wide)
                    pos = idx[fast]+(ctx-size)
                    if variant:
                        import torch_variant
                        out[fast] = torch_variant.reference(variant,x[fast],v[:size],s,pos,z)
                    else:
                        out[fast] = contract.reference(
                            x[fast], v[:size], s, pos, unscaled=z,
                            first_pages=size//512 if full_fp else 1, thresholds=cfg["thresholds"])
                if not fast.all():
                    logits = dot[~fast]*(qs[~fast,None]*(128**-0.5))
                    logits.masked_fill_(~x[~fast].isfinite(),-torch.inf)
                    out[~fast] = contract.online_fallback(logits,(v[:size]*s).bfloat16().float())
                expected[sel,head] = out
    return dict(rank=rank, layer=lid, context=ctx, shape=list(observed.shape), binary=binary,
                arm=arm, vs_torch=error(observed,expected), vs_c8=error(observed,c8),
                fallback_pairs=int(actual.sum()), changed_pairs=int((actual!=frozen).sum()))


def worker(args):
    import multiprocessing
    cfg = inputs(args.data)
    target = args.out
    sign = sha256((args.data/"c8-result.json").read_bytes() + (HERE/"reference.py").read_bytes() + (HERE/"torch_variant.py").read_bytes()+ (HERE/"layer_plan.py").read_bytes() +
                  (HERE.parent/"protected910c/contract.py").read_bytes()).hexdigest()
    if (target/"pin").exists():
        assert (target/"pin").read_text() == sign
    else:
        (target/"pin").write_text(sign)
    jobs = [(args.data,cfg,r,i,c) for i in [2,45]+[z for z in range(48) if z not in [2,45]]
            for r in (0,1) for c in BANDS]
    def dest(r,i,c):
        return target/f"{r}-{i:02d}-{c}.json"
    remain=[j for j in jobs if not dest(*j[2:]).exists()]
    if remain:
        with multiprocessing.get_context("spawn").Pool(
                args.workers, initializer=configure, initargs=(args.threads,args.workers)) as pool:
            for n,row in enumerate(pool.imap_unordered(evaluate,remain),1):
                f=dest(row["rank"],row["layer"],row["context"])
                temp=f.with_suffix(".tmp")
                temp.write_text(json.dumps(row,allow_nan=False))
                temp.replace(f)
                print("REF",n,row["rank"],row["layer"],row["context"],row["vs_torch"]["l2"],flush=True)
    rows=[json.loads(dest(*j[2:]).read_bytes()) for j in jobs]
    assert len(rows)==288
    metrics = {}
    for key in ("vs_torch","vs_c8"):
        metrics[key] = {"max":max(x[key]["l2"] for x in rows),
                        "pooled":math.sqrt(sum(x[key]["error_sq"] for x in rows) /
                                           sum(x[key]["reference_sq"] for x in rows))}
    print("SUMMARY",metrics,flush=True)
    (target/"results.json").write_text(json.dumps({"pin":sign,"metrics":metrics,"rows":rows},allow_nan=False))
    assert metrics["vs_torch"]["max"]<.01


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data",type=Path)
    cli.add_argument("--workers",type=int,default=8)
    cli.add_argument("--threads",type=int,default=5)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--cpu-first",type=int,help="Pin only this CPU verification container to a free core range")
    cli.add_argument("--inside",action="store_true")
    args=cli.parse_args()
    if args.inside:
        return worker(args)
    import verify
    data=args.data.resolve(strict=True)
    assert verify.REPORTS in data.parents and data.name=="paired"
    assert 1<=args.threads<=12 and 1<=args.workers<=32
    inputs(data)
    out=args.out or Path(tempfile.mkdtemp(dir=data,prefix="torch-"))
    out=out.resolve(strict=True)
    assert out.parent==data and out.name.startswith("torch-")
    print("REFERENCE",out,flush=True)
    image = subprocess.check_output(["docker","image","inspect",verify.IMAGE,"--format","{{.Id}}"],text=True).strip()
    assert image==verify.PIN
    extra=[]
    if args.cpu_first is not None:
        lo=args.cpu_first
        hi=lo+args.workers*args.threads-1
        assert set(range(lo,hi+1))<=os.sched_getaffinity(0)
        extra=["--cpuset-cpus",f"{lo}-{hi}"]
    subprocess.run(["docker","run",*extra,"--rm","--runtime=runc","--network","none","--pull=never",
                    "--ipc=private","-e","TORCH_DEVICE_BACKEND_AUTOLOAD=0","-e","OPENBLAS_NUM_THREADS=1",
                    "-e",f"OMP_NUM_THREADS={args.threads}", "--cpus",str(args.workers*args.threads),
                    *verify.mount(HERE.parent,"/src"),*verify.mount(data,"/data"),*verify.mount(out,"/out","rw"),
                    "--entrypoint","/usr/bin/nice",verify.IMAGE,"-n","12","python3","-B","-u",
                    "/src/fusion910c/reference.py","/data","--out","/out","--inside","--workers",str(args.workers),
                    "--threads",str(args.threads)],check=True)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    main()
