"""CPU screen on a deterministic stratified subset of real P800 64-row banks.

All errors here are algorithm deltas, not implementation acceptance. V and K
are reconstructed from the frozen P800 cache; no claim about projection drift.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path

import torch

KEY = "a2cf0c9d9412bc332bffd49e032f70e9e2c39d9aed3a69310ae1db83ba91b18a"
VALUE = "56eac415dd221d665099288ee6fb8470f3730179a314a6596df83fb7f31222ce"


def table(path, sha, group, field):
    b = Path("/tables", path).read_bytes()
    if sha256(b).hexdigest() != sha:
        raise ValueError(path)
    records = json.loads(b)[group]
    items = []
    for rank in (0, 1):
        a = torch.tensor([z["values"] for z in records[rank]], dtype=torch.bfloat16)
        assert a.shape == (48, 2, 128) and torch.isfinite(a).all() and float(a.min()) > 0.
        for t, row in zip(a, records[rank]):
            assert sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest() == row[field]
        items.append(a.float())
    return torch.cat(items, dim=1)


def weights(values, block, banks, levels, phase, fixed):
    rows, keys = values.shape
    padded = (keys+block-1)//block*block
    data = torch.nn.functional.pad(values, (0, padded-keys)).reshape(
        rows//banks, banks, padded//block, block)
    if fixed:
        step = 1./fixed
    else:
        step = data.amax((1, 3), keepdim=True).clamp_min(1.e-30)/levels
    x = data/step
    if phase:
        shifts = ((((torch.arange(block)*5) % 16)+.5)/16-.5).float()
        x = x+shifts
    return (x.round().clamp(0, levels)*step).reshape(rows,padded)[:, :keys]


class Errors:
    def __init__(self):
        self.errors = defaultdict(lambda: [0., 0., 0., 0.])

    def add(self, name, output, truth):
        if not torch.isfinite(output).all():
            raise ValueError(name)
        err = float((output-truth).square().sum(dtype=torch.float64))
        amp = float(truth.square().sum(dtype=torch.float64))
        totals = self.errors[name]
        totals[0] += err
        totals[1] += amp
        totals[2] = max(totals[2], math.sqrt(err/max(1.e-25,amp)))
        totals[3] += truth.shape[0]

    def scores(self):
        return {name:dict(l2=math.sqrt(a/b), worst_bank=c, rows=int(n))
                for name,(a,b,c,n) in self.errors.items()}


def sample(layer, banks, sk, sv):
    src = torch.load(f"/input/tail-layer-{layer}.pt", map_location="cpu", weights_only=True)
    state = torch.load(f"/states/state-{layer}.pt", map_location="cpu", weights_only=True)
    q,k,v,qs,ks = (src[key] for key in ("q","k","v","qs","ks"))
    assert q.dtype == k.dtype == torch.int8
    ctx = k.shape[1]
    assert ctx == 32768
    # Physical sorting matches the K640 calibration pass; select whole banks,
    # including the tails of the sampled anchor distribution.
    layout = torch.arange(32*8192).view(4,8,16,8,64).permute(2,0,3,1,4).flatten()
    ordered = layout[torch.argsort(state["inverse"].flatten().long())].view(-1,64)
    anchor = state["center"].view(-1,64)
    assert (anchor[:, :1] == anchor).all()
    report = Errors()
    col = torch.arange(ctx)
    scale_stats = []
    for h in range(4):
        key = k[h].float().T.contiguous()
        value = v[h].float()
        # Frozen keys multiplied by their per-token step. Re-encode only for
        # the separate static-key ablation, never feed a floating QK kernel.
        restored = key.T*ks[h,:,None]
        kstep = sk[h]
        kc = (restored/kstep).round().clamp(-127,127)
        train = value[256:8192]
        step = train.abs().amax(0).clamp_min(1.e-5)/127
        avg = train.mean(0)
        asc = sv[h]
        scale_stats.append(dict(head=h, static_v_over_prefix_median=float((asc/step).median()),
                                static_k_clip=float((restored.abs()>kstep*127).float().mean()),
                                static_v_clip=float((value.abs()>asc*127).float().mean()),
                                prefix_v_clip=float(((value-avg).abs()>step*127).float().mean())))
        for b in range(banks):
            window = (13*b+3*h)%16
            segment = (5*b+2*h)%8
            band = (b+3*h)%8
            bidx = ((window*32+h*8+segment)*8+band)
            r = ordered[bidx]
            pos = r % 8192 + ctx-8192
            assert (r//65536==h).all()
            assert int(pos.min())//64 == int(pos.max())//64
            end = int(pos.min())//512*512
            live = col[None,:]<=pos[:,None]
            qq = q.view(-1,128)[r].float()
            qqs = qs.flatten()[r,None]
            raw = qq@key
            z = (raw/160000.).half().float()*ks[h].half().float()
            z *= (qqs*160000.).half().float()
            z -= anchor[bidx,:,None]
            factor = float(state["factors"][h])
            # The causal panel uses a compensating shift and scaled V.
            z[:,end:] -= math.log(factor)
            p = z.masked_fill(~live,-torch.inf).exp().half().float()
            p[:,end:] *= factor
            mass = p.sum(1,keepdim=True)
            assert (mass>0).all() and torch.isfinite(mass).all()
            target = (p @ value) / mass
            outside = (col<640) | (col>=end)
            inner = p.clone()
            inner[:,outside]=0
            edge = p-inner
            def recover(weights, code, scale, center, fp_mass=True, first=edge):
                denom = mass if fp_mass else (weights+first).sum(1,keepdim=True)
                correction = first @ (value-center)
                return ((weights@code)*scale+correction)/denom.clamp_min(1.e-20)+center
            def add(name, out):
                report.add(name, out, target)
            report.add("sample_fp_contract", state["out"][pos-(ctx-8192), r//8192].float(),
                       target.bfloat16().float())
            staticq = qq*qqs*kstep
            newscale = staticq.abs().amax(1,keepdim=True).clamp_min(1.e-8)/127
            newq = (staticq/newscale).round().clamp(-127,127)
            newz = (newq@kc.T)*newscale
            attn = newz.masked_fill(~live,-torch.inf).softmax(1)
            ideal = ((raw*qqs*ks[h]).masked_fill(~live,-torch.inf).softmax(1)@value)
            report.add("static_k_refold", attn@value, ideal)
            refold_v = avg
            asc_code = (value/asc).round().clamp(-127,127)
            asc_center = (asc_code[:8192].mean(0)*.9375).round()
            block_code = ((value-refold_v)/step).round().clamp(-127,127)
            no_center = (value/step).round().clamp(-127,127)
            raw_v = value-avg
            add("v_only_prefix",recover(inner,block_code,step,avg))
            add("v_only_static",recover(inner,(asc_code-asc_center).clamp(-128,127),asc,asc_center*asc))
            for block, shared, levels, phase in (
                (128,1,127,0),(512,1,127,0),(640,1,127,0),(1280,1,127,0),
                (2560,1,127,0),(640,4,127,0),(640,16,127,0),(640,64,127,0),
                (640,64,127,1),(640,64,255,1),(128,1,255,1)):
                ww = weights(inner,block,shared,levels,phase,0)
                tag = f"k{block}_r{shared}_p{levels}_phase{phase}"
                add(tag,recover(ww,block_code,step,avg))
                if shared==1 or block==640:
                    add(tag+"_code_mass",recover(ww,block_code,step,avg,False))
                if tag=="k640_r1_p127_phase0":
                    add("pv_static",recover(ww,(asc_code-asc_center).clamp(-128,127),asc,asc_center*asc))
                    add("pv_nocenter",recover(ww,no_center,step,0.))
                    add("p_only",recover(ww,raw_v,1.,avg))
            for gain in (64,1024,16384,262144):
                w = weights(inner,640,1,127,0,gain)
                add(f"fixed{gain}_prefix",recover(w,block_code,step,avg,False))
                if gain==1024:
                    add("fixed1024_diagnostic",recover(w,(value*32).round().clamp(-127,127),1./32,0.,False))
            # Window sizes are exact multiples of a hardware panel at run time.
            for cutoff in (640,1280,2560,5120,10240):
                prefix = 640
                pick = (col>=prefix) & (col<end-cutoff)
                edge_only=p.clone()
                edge_only[:,pick]=0.
                add("local"+str(cutoff),(edge_only@value)/edge_only.sum(1,keepdim=True).clamp_min(1.e-20))
        print("COMPLETE",layer,h,flush=True)
    return dict(scale_stats=scale_stats,metrics=report.scores())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--banks",type=int,default=8)
    args=cli.parse_args()
    torch.set_num_threads(6)
    ks=table("keyScale1/dev_k.json",KEY,"ranks","scale")
    vs=table("vcal1/dev_scale.json",VALUE,"rows","quantized")
    result={}
    for n in (144,191):
        result[n]=sample(n,args.banks,ks[n%48],vs[n%48])
        Path("algorithm.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
        print(n,{k:round(x["l2"]*100,3) for k,x in result[n]["metrics"].items()})
