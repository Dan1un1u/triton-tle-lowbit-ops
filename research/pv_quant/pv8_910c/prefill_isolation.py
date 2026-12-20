"""Isolate prefill Attention errors while retaining C8 decode and the MoE graph.

All four arms run the frozen C8 kernel. Three diagnostic arms replace the
last three prefill outputs with independent vendor BF16 attention calls.
No latency comparison is valid for these deliberately redundant operations.
Scales and NZ codes consumed by decode are never overwritten.
"""

import sys
from hashlib import sha256
from pathlib import Path

import score_control as base

ARMS = ("c8", "bf", "k", "kv")
ORDERS = [[ARMS[(j + i) % 4] for j in (0, 1, 3, 2)] for i in range(4)]
HASHES = {
    "hybrid_attention.py": "ee1afd872ce8862fcd7f3484a56748e968ab1c536740d8bd71564369f1e58c46",
    "live_fused_rope.py": "d059fb688c5c936f33b688ac6cd1c4d0f97d85df944f444b428fa3755f65cd49",
}

SETTING = """
    def flagos_isolation_mode(self, arm, proof):
        import live_probe as p
        assert arm in ('c8','bf','k','kv') and p.MODE == 'frozen'
        p.ISO, p.PROVE = arm, proof
        p.ROWS.clear()
        p.PROOFS.clear()
        return self.rank

    def flagos_isolation_results(self):
        import live_probe as p
        return dict(rank=self.rank,arm=p.ISO,rows=list(p.ROWS),proofs=list(p.PROOFS))
"""

# Capture an independent BF16 RoPE output while the unmodified producer
# continues to fill the real packed cache. Only one live layer per rank.
PRODUCER = """
            import live_probe as iso
            if iso.ISO is not None and iso.ISO != 'c8':
                assert not self.verify and getattr(state, 'iso_raw', None) is None
                raw = tuple(torch.empty_like(x) for x in (q, k, v))
                original(data, *raw, *args[4:], **kwargs)
                state.iso_raw = tuple(x.view(CONTEXT, -1, DIM) for x in raw)
"""

PROBE = """
ISO = None
PROVE = False
PROOFS = []
ROWS = []


def iso_check(query,k,v,output,layer,context):
    assert query.shape == output.shape == (8192,16,128)
    assert k.shape == v.shape == (context,2,128)
    assert all(t.dtype==torch.bfloat16 for t in (query,k,v,output))
    at = [0, 4095, 8191]
    picks = torch.tensor(at, device=query.device)
    q, y = [t.index_select(0,picks).float().cpu() for t in (query,output)]
    kc,vc = k.cpu().float(), v.cpu().float()
    valid = torch.arange(context)[None, :] <= (torch.tensor(at) + context - 8192)[:,None]
    groups = []
    for h in range(2):
        logits = (q[:,h*8:h*8+8] @ kc[:,h].T) * (128**-0.5)
        s = torch.softmax(logits.masked_fill(~valid[:,None,:], float('-inf')), dim=-1)
        groups.append(s @ vc[:,h])
    ref=torch.cat(groups,dim=1).bfloat16().float()
    err=float((y-ref).norm()/ref.norm().clamp_min(1e-12))
    assert torch.isfinite(y).all().item() and err < 0.01,(ISO, layer, context, err)
    PROOFS.append([layer,context,err])


def iso_swap(shared, layer_id, context, output, run):
    # C8's packed arrays are logically contiguous, separate from the
    # vendor's block-mapped BF16 pages. Materialize a read-only view for
    # the diagnostic only. C8 feeds all decodes, including on bf.
    assert MODE == 'frozen' and ISO in ('c8','bf','k','kv')
    assert shared.page_size == 512 and context in (8192,16384,24576,32768)
    if ISO=='c8':
        ROWS.append([layer_id,context,'unchanged'])
        return output
    q,k,v=shared.iso_raw
    start=context-8192
    assert tuple(q.shape)==(32768,16,128) and k.shape==v.shape==(32768,2,128)
    if context==8192:
        assert shared.packed[0].dtype == shared.packed[1].dtype == torch.int8
        # Dequantize from precisely the NZ bytes produced by the fused path.
        for idx,t in enumerate((k,v)):
            if idx >= {'bf':0,'k':1,'kv':2}[ISO]:
                continue
            raw=shared.packed[idx][:64]
            assert tuple(raw.shape)==(64,2,4,512,32)
            buf=raw.permute(0,3,1,2,4).contiguous().view(32768,2,128)
            assert shared.scales[idx].shape==(2,128)
            t.copy_((buf.float()*shared.scales[idx].float()).bfloat16())
    # Keep the first native-prefill output intact. Populate the extra
    # BF16 cache with the chosen history even for its first 8192 slots.
    dest = torch.empty_like(output) if start==0 else output
    assert (dest.data_ptr()!=output.data_ptr()) == (start==0)
    out=run(q[start:context],k[start:context],v[start:context],dest)
    assert out is dest
    if PROVE and start and layer_id in (0,2,47):
        iso_check(q[start:context],k[:context],v[:context],out,layer_id,context)
    ROWS.append([layer_id,context,'prepare' if not start else ISO])
    if context==32768:
        shared.iso_raw=None
    return output
"""

CONSUMER = """                result = dispatch_shared(self, shared, query, key, value, output, native, context, layer_name)
                import live_probe as iso
                if iso.ISO is None:
                    return result
                assert result is output and not impl.enable_c8_quant
                def native_extra(q,k,v,d):
                    return stock(impl, layer, q, k, v, kv_cache, meta, output=d,
                                 output_scale=output_scale, output_block_scale=output_block_scale)
                return iso.iso_swap(shared, layer_id, context, result, native_extra)"""

TASKS = """
        if pv_cfg.get("tasks") is not None:
            from tokenizers import Tokenizer
            from paired_tasks import get_benchmark, long_pair, benchmark_score
            from e2e_bench_common import token_hash
            prompts=get_benchmark()
            control=pv_cfg["isolation"]
            n=control["length"]
            assert pv_cfg["no_expand"] and len(prompts)==pv_cfg["task_count"] and not rounds
            assert n<=len(prompts)==64 and n in (4,64)
            report["diagnostic_only"]=True
            report["tasks"]=[]
            tok=Tokenizer.from_file("/models/int8/tokenizer.json")
            for index in range(n):
                ids,meta=long_pair(prompts,index)
                order=control["orders"][index%4]
                case=dict(index=index,input_sha=token_hash(ids),id=meta["id"],
                          kind=meta["kind"],order=order)
                for arm in order:
                    label="pv-frozen-iso-"+arm+"-"+str(index)
                    enable(engine,"flagos_select_pv","frozen")
                    enable(engine,"flagos_isolation_mode",arm,index==0)
                    start=get_test_workers("arg_cache")
                    entry=run(candidate,label)
                    paths=sorted(get_workers(engine,"flagos_isolation_results"),key=lambda v:v["rank"])
                    workers=validate("frozen")
                    end=sorted(get_workers(engine,"flagos_host_decode_status"),key=lambda z:z["rank"])
                    calls=[]
                    routes=[]
                    for rn,(prev,now,worker,path) in enumerate(zip(start,end,workers,paths,strict=True)):
                        assert rn==prev["rank"]==now["rank"]==worker["rank"]==path["rank"]
                        assert path["arm"]==arm and now["active"]==prev["active"]
                        assert now["graph_fallbacks"]==prev["graph_fallbacks"]
                        calls.append(now["graph_calls"]-prev["graph_calls"])
                        assert worker["hits"]==[] and worker["mode"]=="frozen"
                        expect=[[l,c,'unchanged' if arm=='c8' else ('prepare' if c==8192 else arm)]
                                for l in range(48) for c in (8192,16384,24576,32768)]
                        assert path["rows"]==expect
                        pr=path["proofs"]
                        wanted=[(l,c)for l in (0,2,47)for c in (16384,24576,32768)] if index==0 and arm!='c8' else []
                        assert [(l,c)for l,c,v in pr]==wanted
                        assert all(0<=v<.01 for _,_,v in pr)
                        routes.append(dict(rank=rn,proofs=pr,rows=len(expect),arm=arm,
                           output_changes=144 if arm!='c8' else 0))
                    assert calls==[127,127]
                    got=pv_ids.pop(label)
                    assert len(got)==128 and entry["output_token_sha256"]==token_hash(list(got))
                    sc=benchmark_score(tok,got,meta["answer"])
                    case[arm]=dict(**sc,replays=calls,paths=routes)
                report["tasks"].append(case)
                print("ISO_RESULT",index,order, flush=True)
                if index%4==3:
                    write(output,report)
"""


def patch(m, stage, args, cfg, pilot):
    assert cfg["benchmark"] and cfg["no_expand"] and cfg["natural"] and not cfg["capture"]
    assert not args.rounds and not args.teacher
    assert cfg["baseline"] == base.C8 and cfg["sha"] == base.TAIL
    assert cfg["mid_sha"] == base.MID and m.F16 == base.WIDE
    assert cfg["layers"] == list(range(48)) and cfg["contexts"] == [16384, 24576, 32768]
    assert cfg["task_count"] == 64
    for file, pin in HASHES.items():
        assert m.digest(stage / file) == pin, file
    f = stage / "live_fused_rope.py"
    key = "            shadow = None"
    m.replace_once(f, key, PRODUCER + key)
    f = stage / "hybrid_attention.py"
    key = "                return dispatch_shared(self, shared, query, key, value, output, native, context, layer_name)"
    m.replace_once(f, key, CONSUMER)
    f = stage / "live_probe.py"
    m.replace_once(f, 'MODE = "frozen"', PROBE + '\nMODE = "frozen"')
    pins = {}
    for file in (*HASHES, "live_probe.py", "bench_c8_vllm_32k.py"):
        file_path = stage / file
        compile(file_path.read_text(), str(file_path), "exec")
        pins[file] = m.digest(file_path)
    cfg["isolation"] = {
        "length": 4 if pilot else 64,
        "orders": ORDERS,
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "pins": pins,
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    import live

    pilot = "--pilot" in sys.argv
    if pilot:
        sys.argv.remove("--pilot")
    parent = live.patch

    def hook(m, stage, args, cfg):
        parent(m, stage, args, cfg)
        patch(m, stage, args, cfg, pilot)

    live.METHODS += SETTING
    live.TASK_PHASE = TASKS
    live.patch = hook
    live.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
