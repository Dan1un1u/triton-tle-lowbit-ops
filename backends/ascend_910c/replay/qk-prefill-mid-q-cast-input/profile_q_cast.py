"""Measure Q quantization and its data-movement floor on actual mid-prefill snapshots."""
from functools import partial
import json
from pathlib import Path
from statistics import median
import sys

import torch
import torch_npu
from quant_attention import cache
from replay_mid import CONTEXTS, NativeQueryQuantizer, capture, digest, graph_samples


FIXTURES = Path("/mid/fixtures")
ROUNDS = 48


def reference(q):
    v = q.float()
    maximum = v.abs().amax(dim=-1)
    s = torch.where(maximum > 0, maximum / torch.full_like(maximum, 127), 1.0)
    return torch.round(v / s[...,None]).clamp(-127,127).to(torch.int8), s


def checks(buf, expected):
    qc, qs = (t.cpu() for t in (buf.codes,buf.scales))
    ref, scale = expected
    den = (ref.float() * scale[..., None]).norm().item()
    delta = (qc.float() * qs[..., None] - ref.float() * scale[..., None]).norm().item()
    return dict(codes_different=int((qc != ref).sum()), scales_different=int((qs != scale).sum()),
                max_abs_scale_ulp=int((qs.view(torch.int32)-scale.view(torch.int32)).abs().max()),
                relative_l2=delta / den if den > 0 else delta,
                all_finite=bool(qs.isfinite().all()),
                zero_row_scale_ok=bool((qs[(ref==0).all(dim=-1)]==1).all()))


def stress_input(q):
    sample = q.clone()
    rows = sample.view(-1,128)
    rows[:129].zero_()
    maximum = (torch.arange(128, dtype=torch.float32) / 128 + 1).to(torch.bfloat16)
    rows[:128,0] = maximum
    half = (maximum * 0.5).view(torch.int16)
    for i, offsets in enumerate(((0,0),(-1,-1),(1,1))):
        probe = (half + offsets[0]).view(torch.bfloat16)
        rows[:128,1+i*2] = probe
        rows[:128,2+i*2] = -probe
    return sample


@torch.inference_mode()
def main(out):
    torch.npu.set_device(0)
    torch.npu.config.allow_internal_format = False
    torch.set_num_threads(4)
    manifest = json.loads((FIXTURES.parent / "optimized.json").read_bytes())
    cases = [x for x in manifest["fixtures"] if x["layer"]==2]
    assert len(cases)==4
    work=out.parent / "query"
    work.mkdir()
    for name in ("native", "exact_cast"):
        (work / name).mkdir()
    native = NativeQueryQuantizer(torch.bfloat16, work / "native")
    fast = NativeQueryQuantizer(torch.bfloat16, work / "exact_cast")
    fast.binary = Path("/result/exact-cast.o")
    result = dict(completed=False, rounds=ROUNDS, binary_sha256=digest(fast.binary), cases=[])
    for meta in sorted(cases,key=lambda x:(x["context"],x["rank"])):
        file=FIXTURES / meta["file"]
        assert digest(file)==meta["sha256"]
        q=torch.load(file,map_location="cpu",weights_only=True)["query"]
        assert q.shape==(8192,16,128) and q.dtype==torch.bfloat16 and q.is_contiguous()
        x=q.npu()
        options=dict(num_warps=4,multibuffer=False)
        buffers={name:cache._empty_token_rows(x,8) for name in ("native","exact_cast")}
        def call(name, engine):
            b=buffers[name]
            engine[(4096,1,1)](x,b.codes,b.scales,131072,2048,128,16,128,32,0,**options)
        calls={"native":partial(call,"native",native),"exact_cast":partial(call,"exact_cast",fast)}
        graphs={name:capture(call) for name,call in calls.items()}
        # All timing uses the original real input. Numerical checks are separate.
        times=graph_samples(graphs,ROUNDS)
        verification={}
        for tag, y in (("real",q),("ties_neighbors_and_zero",stress_input(q)),("same_graph_restored",q)):
            x.copy_(y)
            exp=reference(y)
            for name,g in graphs.items():
                g()
                torch.npu.synchronize()
                verification.setdefault(name,{})[tag]=checks(buffers[name],exp)
            for field in ("codes","scales"):
                assert torch.equal(getattr(buffers["native"],field),getattr(buffers["exact_cast"],field)),(meta,tag,field)
        for name, rows in verification.items():
            assert rows["real"]==rows["same_graph_restored"],name
        med={name:median(vals)*1000 for name,vals in times.items()}
        print("FLAGOS_Q_CAST",meta["context"],meta["rank"],med,flush=True)
        result["cases"].append(dict(fixture=meta,median_us=med,samples_ms=times,checks=verification,bitwise=True))
        out.write_text(json.dumps(result,indent=2)+"\n")
    result["completed"]=True
    out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
