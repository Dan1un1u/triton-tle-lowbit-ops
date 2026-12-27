"""Replay true staged operands for complete 8K query chunks. Time and check stability."""
import argparse
import json
import os
import hashlib
from pathlib import Path

import torch
from graph import HISTORY, TAIL, capture_graph, digest, manifest, native, read, time_graphs
from runtime import Workspace


def diff(a,b):
    e = float((a.float()-b.float()).norm())
    norm = float(b.float().norm())
    assert norm>0
    return e/norm


def check_build(folder):
    record = manifest(folder)
    assert record == json.loads((folder/"build.json").read_text())
    return record


def audit(ws, data):
    q,k,v,pt,seq,offsets,ctx,scale = data
    ids = pt[0,:ctx//64].long().cpu()
    def logical(x):
        return x.cpu().index_select(0,ids).flatten(0,1)
    vf = logical(v.codes).float()*logical(v.scales).float()[...,None]
    kf = logical(k.codes)
    fit = vf[256:8192]
    peak = 254 if ws.e4 else 127
    center = fit.mean(0)
    step = fit.abs().amax(0).clamp(min=1.e-5)*(1./peak)
    meta = ws.meta.cpu().reshape(2,4,128)
    errors = [float((x-y).abs().max()) for x,y in zip(meta,(center,step))]
    assert torch.allclose(center,meta[0],rtol=1.e-4,atol=1.e-5),errors
    assert torch.allclose(step,meta[1],rtol=1.e-5,atol=1.e-8),errors
    def unpack(z):
        if ws.major:
            z=z.view(-1,4,64,128).transpose(1,2)
        return z.cpu().reshape(-1,4,128)
    assert torch.equal(unpack(ws.key),kf)
    v0 = (vf-meta[0])/meta[1]
    vc = (v0.clamp(-448,448).to(torch.float8_e4m3fn).view(torch.int8) if ws.e4 else
          v0.round().clamp(-127,127).to(torch.int8))
    region = slice(ws.prefix*64,ctx-ws.suffix*64)
    mismatch = float((vc[region]!=unpack(ws.hist)[region]).float().mean())
    real = ws.value.cpu().flatten(0,1)
    if ws.epi:
        vf = v0
    tail = 8192+ws.suffix*64
    spans = torch.cat((torch.arange(ws.prefix*64),torch.arange(ctx-tail,ctx)))
    protected = real[spans]
    expected = vf[spans].half()
    # MUSA's fast FP32 divide can move a value on a half-way boundary one
    # FP16 unit. Verify all protected values in integer ULPs, including zeros.
    ulp = int((protected.view(torch.int16).int()-expected.view(torch.int16).int()).abs().max())
    rate = float((protected!=expected).float().mean())
    print("stage meta abs", errors,"code mismatch",mismatch,"fp16 ULP",ulp,"rate",rate)
    assert mismatch < .00002 and torch.isfinite(protected).all()
    assert (ws.epi and ulp<=1 and rate<.001) or ulp==0
    return dict(meta_max_abs=errors,code_mismatch=mismatch,fp16_max_ulp=ulp,fp16_mismatch=rate)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("variants",nargs="+")
    for k,v in dict(layer=47, context=32768, block=16, cols=128, repeats=15).items():
        p.add_argument("--"+k,type=int,default=v)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--stress",type=int,default=0)
    p.add_argument("--split",action="store_true")
    p.add_argument("--tail-id",default="epi",choices=("epi","epi0","epi1","epi5","epi51","epi2","epi6","epi7","epi8","epi9","epi10","epi11","epi12","epi13","epi14","epi15","epi16","epi17","epi18","epi19","epi20","epi21","epi22","epi23","epi64","epi67"))
    p.add_argument("--save",type=Path)
    a=p.parse_args()
    data = read(a.context,a.layer)
    q,k,v,t,l,o,ctx,scale = data
    print(q.codes.shape,k.codes.stride(),v.codes.stride())
    control = torch.empty_like(q.codes,dtype=torch.bfloat16)
    def original():
        assert native.prefill_paged_attention(q,k,v,t,l,o,control,ctx,scale)
        return control
    original()
    ops = {"frozen":original}
    results = {"frozen":[digest(HISTORY),digest(TAIL)]}
    fingerprints = {}
    for name in a.variants:
        guard, = [f for f in name.split("-") if f.startswith("g") and "x" in f]
        direct = any(x in name.split("-") for x in ("direct","compact"))
        hist = a.directory/name
        tail = a.directory/(("clean-" if direct else a.tail_id+"-" if "epi" in name.split("-") else "tail-")+guard)
        if a.tail_id in ("epi0","epi6","epi7","epi8","epi9","epi10","epi11","epi12","epi13","epi14","epi15","epi16","epi17","epi18","epi19","epi20","epi21","epi22","epi23","epi64","epi67"):
            assert set(name.split("-")) & {"join","joint","joinv","waitq","separate"}
        elif a.tail_id!="epi":
            assert ("h320" if a.tail_id=="epi2" else "h160") in name.split("-")
        original_tail = direct and guard=="g0x0"
        builds = [check_build(hist), {"candidate.so":digest(TAIL)} if original_tail else check_build(tail)]
        ws = Workspace(data,hist/"candidate.so",TAIL if original_tail else tail/"candidate.so",name,a.block,a.cols)
        out = torch.empty_like(control)
        if "clock" in name:
            raise ValueError("Use trace_loop.py to allocate the diagnostic clock buffer")
        ws.run(out)
        saved=out.cpu()
        ws.run(out)
        l2 = diff(saved,control.cpu())
        stable = torch.equal(saved,out.cpu())
        print(name,"algorithm_l2",l2,"stable",stable)
        assert stable
        graph, _ = capture_graph(torch.musa,lambda:ws.run(out))
        out.fill_(float("nan"))
        ws.state.fill_(float("nan"))
        ws.meta.fill_(float("nan"))
        graph.replay()
        assert torch.equal(saved,out.cpu()),"incomplete graph capture"
        if a.stress:
            ref = out.clone()
            for i in range(a.stress):
                ws.state.fill_(i-13.)
                out.fill_(float("nan"))
                graph.replay()
                assert torch.equal(ref,out), (name,i,"unstable replay")
        if a.save:
            a.save.mkdir(parents=True,exist_ok=True)
            torch.save(saved,a.save/(name+".pt"))
        finger = hashlib.sha256(saved.view(torch.uint8).numpy()).hexdigest()
        pair = name.replace("-vendor-", "-")
        if pair in fingerprints:
            assert fingerprints[pair]==finger, "warp publication differs from explicit barrier"
        fingerprints[pair]=finger
        results[name] = dict(builds=builds,algo_l2=l2,stable=stable,output_sha256=finger,
                             stress=a.stress, replay_verified=True)
        results[name]["resources"] = []
        import ctypes
        for lib,_ in ws.parts:
            info = (ctypes.c_int*5)()
            assert lib.flagos_native_resources(info)==0
            occ = ctypes.c_int()
            assert lib.flagos_native_occupancy(ctypes.byref(occ))==0
            results[name]["resources"].append([*info,occ.value])
        print(results[name]["resources"])
        if a.audit:
            results[name]["stage"] = audit(ws,data)
        ops[name] = lambda w=ws,z=out:w.run(z)
        if a.split:
            ops[name+".cal"] = ws.calibrate
            ops[name+".stage"] = ws.stage
            ops[name+".history"] = lambda w=ws,z=out:w.launch(0,z)
            ops[name+".tail"] = lambda w=ws,z=out:w.launch(1,z)
    times = time_graphs(ops,a.repeats)
    print(times["median_ms"])
    a.output.write_text(json.dumps(dict(gpu=os.environ["PV_GPU"],layer=a.layer,context=ctx,
                           block=a.block,cols=a.cols,tail_id=a.tail_id,runtime=digest(Path(__file__).with_name("runtime.py")),
                           details=results, **times),indent=2,allow_nan=False))


if __name__=="__main__":
    main()
