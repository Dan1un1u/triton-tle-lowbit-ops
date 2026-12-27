"""Untimed production snapshots. Do not export any Q, K, V or output tensors.

Capture once at the real packed boundary, without rerunning RoPE or the
quantizer. Check the full result with PyTorch after releasing the model.
The separate operator test covers raw projection outputs through KV writing.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def unpack(packed, key):
    # Invert the *physical* page permutation, never use the staged P/V
    # representation as reference input.
    if key:
        z = packed.reshape(-1,4,4,16,4,4,8).permute(0,2,5,4,1,3,6)
    else:
        z = packed.reshape(-1,4,4,8,4,16,4).permute(0,2,4,6,1,3,5)
    return z.contiguous().view(-1,4,128)


class Capture:
    def __init__(self, layers, case=None):
        self.layers = set(layers)
        self.folder = Path("/captured")
        if case is not None:
            assert type(case) is int and 0 <= case < 64
            self.folder = self.folder / f"case-{case}"
            self.folder.mkdir(mode=0o700)
        self.records = []
        self.seen = set()
        self.tables = {}
        assert self.layers and self.layers <= set(range(48))

    def save(self, n, layer, variant, q, k, v, table, lengths, out, meta, flags):
        if layer not in self.layers:
            return
        assert (layer,n) not in self.seen and lengths.item()==n and n in (8192,16384,24576,32768)
        assert out.shape == (8192,32,128) and out.dtype==torch.bfloat16
        visible = table[0,:n//64].cpu().tolist()
        assert self.tables.get(layer,[]) == visible[:-128] and len(set(visible)) == n//64
        assert min(visible)>=0 and max(visible)<k.codes.size(0)
        self.tables[layer] = visible
        pages = table[0,n//64-128:n//64].long()
        copy = lambda x:x.detach().to(device="cpu",copy=True).contiguous()
        item = {"query":copy(q.codes.reshape(8192,32,128)), "scale":copy(q.scales.reshape(8192,32)),
                "output":copy(out)}
        for tag, cache in (("k",k),("v",v)):
            assert cache.codes.shape[1:] == (64,4,128)
            item[tag] = copy(cache.codes.index_select(0,pages))
            item[tag+"s"] = copy(cache.scales.index_select(0,pages).reshape(8192,4))
        file = self.folder / f"live-{layer}-{n}.pt"
        assert not file.exists()
        torch.save(item,file)
        self.records.append(dict(layer=layer,keys=n,variant=variant,bytes=file.stat().st_size,
                            shift=meta[1028:1032].cpu().tolist(),flags=int(flags.count_nonzero())))
        self.seen.add((layer,n))

    def result(self):
        assert self.seen == {(l,k*8192) for l in self.layers for k in range(1,5)}
        return self.records


def run(engine, report, opts):
    from pv_common import inputs, read_inputs
    layers = list(range(48)) if opts.snapshot_layers == "all" else list(map(int,opts.snapshot_layers.split(",")))
    assert sorted(set(layers)) == layers and min(layers)>=0 and max(layers)<48
    if not opts.snapshot_cohort:
        prompt=inputs()[0] if opts.snapshot_case<0 else read_inputs([0],None)[0][opts.snapshot_case][2][1]
        _one(engine,report,opts,layers,prompt,opts.snapshot_case,False)
        return
    cases=[int(v) for v in opts.snapshot_cohort.split(",")]
    assert cases==sorted(set(cases)) and 0<=min(cases)<=max(cases)<64
    assert opts.snapshot_case==-1 and not Path("/unseen/panel.json").exists()
    items=read_inputs([0],None)[0]
    for case in cases:
        shard,index,sample=items[case]
        assert shard==0 and index==case
        _one(engine,report,opts,layers,sample[1],case,True,sample[0])


def _one(engine,report,opts,layers,prompt,case,many,domain=None):
    from pv_common import rpc,sampler,token_hash
    from system_study import hit_proof
    from bw1000_official_aiter_graph import publish,sample_request
    assert len(prompt)==32768
    assert rpc(engine,"set_live_capture",layers,case if many else None)
    item = sample_request(engine,prompt,sampler(),0)
    records = rpc(engine,"set_live_capture",[])
    a = item["audit"]
    hit_proof(a,report["dataflow"],report["expert_proof"])
    assert a["graph_replays"]==127 and a["pv"]["calls"]==192 and a["frozen_output_steps"]==128
    assert [n for n in a["scheduled_items"] if n] == [8192]*4 + [1]*127
    if "mv_proof" in report:
        assert a["decode_mv"]==report["capture"]["projection_capture"]
    data = dict(diagnostic=True,variant=opts.variant,source=digest(__file__),
                case=case, prompt_digest=token_hash(prompt),layers=layers,
                records=records,binary=report["binary"],stage=report["stage"],
                dataflow=report["dataflow"],audit=a,keys=opts.keys,
                board=report["dispatch"]["pci_bus_id"],producer=report["producer_check"]["sha256"])
    if many:
        assert domain in ("hotpot","squad","lookup")
        data.update(domain=domain,shard=0)
        publish(Path("/captured")/f"case-{case}"/"live.json",data)
        publish(Path(f"snapshot-{case}.json"),data)
    else:
        publish(Path("/captured/live.json"),data)
        publish(Path("snapshot.json"),data)
    print("captured",len(records),"actual outputs",flush=True)


def check(data, selected, path, out=Path("livecheck.json")):
    from pv_ref import reference, per_head
    from operator_base import distance
    import pv_stage as stage

    assert data["diagnostic"] and data["source"] == digest(__file__)
    assert data["stage"] == digest(stage.__file__)
    assert data["board"] == int(os.environ["BW1000_EXPECTED_PCI_BUS"])
    assert data["keys"]==[8192,16384,24576,32768]
    assert data["audit"]["pv"]["calls"]==192 and data["audit"]["graph_replays"]==127
    include = selected or data["layers"]
    assert sorted(set(include))==include and set(include)<=set(data["layers"])
    records = {(t["layer"],t["keys"]):t for t in data["records"]}
    assert len(records)==len(data["layers"])*4
    result = dict(complete=False,binary=data["binary"],stage=data["stage"],case=data["case"],
                  layers=include,prompt_digest=data["prompt_digest"],board=data["board"],
                  snapshot=digest(path/"live.json"),tests=[])
    for layer in include:
        seen = {t:[] for t in ("k","ks","v","vs")}
        for n in data["keys"]:
            row = records[layer,n]
            v = row["variant"]
            file = path / f"live-{layer}-{n}.pt"
            assert file.stat().st_size == row["bytes"]
            x = torch.load(file,weights_only=True,map_location="cpu")
            z = {name:t.cuda() for name,t in x.items()}
            for name, saved in seen.items():
                t = z[name]
                if len(name)==1:
                    t = unpack(t,name=="k")
                saved.append(t)
            qkv = [(z["query"],z["scale"])] + [(torch.cat(seen[k]),torch.cat(seen[k+"s"])) for k in ("k","v")]
            assert qkv[1][0].shape==qkv[2][0].shape==(n,4,128)
            y = z["output"]
            cuts = []
            ref,control,physical,mixed,new,peak = reference(
                (y,None,None),128,256,stage.edge_width(v),stage.k_correction(v),stage.exp_mode(v),
                stage.p_levels(v),stage.centered_fit(v),stage.refit(v),stage.fp_control(v),
                stage.shift_limits(v,n),cuts,stage.aligned_v(v),stage.FRONT[v] if n==8192 else 0,
                stage.range_factor(v,n),None,variant=v,encoded=qkv)
            assert row["shift"] == cuts and torch.isfinite(y).all() and torch.isfinite(ref).all()
            trial = dict(**row,elements=y.numel(),same_l2=distance(y,ref),head_same_l2=per_head(y,ref),
                         pv_only_l2=distance(new,mixed),head_pv_l2=per_head(new,mixed),
                         algorithm_l2=distance(new,physical),actual_l2=distance(y,physical),
                         head_actual_l2=per_head(y,physical),scale_l2=distance(control,physical),
                         exponent_l2=distance(mixed,control),max_mass_log2=peak)
            result["tests"].append(trial)
            print(layer,n,v,*(round(100*t,5) for t in
                  (trial["same_l2"],max(trial["head_same_l2"]),trial["pv_only_l2"],max(trial["head_pv_l2"]))),
                  flush=True)
            del z,x,y,ref,control,physical,mixed,new,qkv
        out.write_text(json.dumps(result,allow_nan=False)+"\n")
    result.update(complete=True,verified=all(t["same_l2"]<.01 for t in result["tests"]))
    out.write_text(json.dumps(result,allow_nan=False)+"\n")
    assert result["verified"]


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--layers",type=int,nargs="+")
    parser.add_argument("--cohort",type=int,nargs="+",choices=range(64))
    args=parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.no_grad():
        root=Path("/cases")
        if args.cohort:
            assert args.cohort==sorted(set(args.cohort))
            seen=set()
            for i in args.cohort:
                sub=root/f"case-{i}"
                source=json.loads((sub/"live.json").read_bytes())
                assert source["case"]==i and source["shard"]==0 and source["prompt_digest"] not in seen
                seen.add(source["prompt_digest"])
                check(source,args.layers,sub,Path(f"livecheck-{i}.json"))
        else:
            check(json.loads((root/"live.json").read_bytes()),args.layers,root)
