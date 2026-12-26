"""Check the output of the live vLLM compact tail against CPU PyTorch."""
from pathlib import Path
import json
import math
import torch

def compare_compact(state):
    from pv_features import HALF_LUT, MODE, SHORT_LUT
    from pv_rounding import fast_weights
    if MODE and state["k"].shape[1] in (24576,32768):
        # Captures prior to the key_tile field used K512 causal tiles.
        state.setdefault("key_tile",512)
        from pv_mixed_reference import mixed_reference
        return mixed_reference(state)
    if MODE not in (0,3):
        raise ValueError("select a supported numerical contract before running acceptance")
    q, k, v = (state[name] for name in ("q", "k", "v"))
    qs, ks = state["qs"], state["ks"]
    output, repair_plan = state["output"], state["repair_plan"]
    shift_ref, factors = (state["center"], state["inverse"]), state["factors"]
    heads, n, width = q.shape
    keys = k.size(1)
    prefix = keys-n
    key_tile = state.get("key_tile", 384)
    use_half = HALF_LUT if keys>16384 else SHORT_LUT
    # Physical before-sort order is [512-token window, KV head, 64-token
    # segment, Q head in KV head, token in segment].
    center,inverse=shift_ref
    ordered=center.flatten().cpu().index_select(0,inverse.cpu().to(torch.int64))
    anchors_compact=(ordered.view(16,4,8,8,64).permute(0,2,4,1,3)
                     .contiguous().view(8192,32))
    expected_windows={window:set(selected) for window,selected in repair_plan}
    out=output.cpu().float()
    columns=torch.arange(keys)
    loss=[]
    amplitudes=[]
    for head in range(heads):
        kv=head//8
        vv=v[kv].half().float()
        kk=k[kv].float().T.contiguous()
        gain=float(factors[kv])
        l2=0.
        norm=0.
        for lo in range(0,n,512):
            hi=lo+512
            query_pos=torch.arange(lo,hi)
            raw=q[head,lo:hi].float()@kk
            live=columns[None,:] <= (prefix+query_pos[:,None])
            selected_rows=torch.tensor([(head,i//128) in expected_windows.get(lo,set()) for i in range(512)])
            boundary=(prefix+(query_pos//64)*64)//key_tile*key_tile
            causal=(columns[None,:]>=boundary[:,None])
            if use_half:
                p=fast_weights(raw, qs[head,lo:hi,None], ks[kv,None,:],
                               anchors_compact[lo:hi,head,None], causal, math.log(gain), live)
            else:
                scores=(raw/160000.).half().float()
                scores.mul_(ks[kv,None,:].half().float())
                scores.mul_((qs[head,lo:hi,None]*160000.).half().float())
                scores.sub_(anchors_compact[lo:hi,head,None])
                scores.sub_(causal*math.log(gain)).masked_fill_(~live,-torch.inf)
                p=scores.exp().half().float()
            p.mul_(torch.where(causal,gain,1.))
            ref=(p@vv)*p.sum(1,keepdim=True).clamp_min(1.e-20).reciprocal()
            if bool(selected_rows.any()):
                s=raw[selected_rows]*qs[head,lo:hi,None][selected_rows]*ks[kv,None,:]
                masks=live[selected_rows]
                shaped=s.masked_fill_(~masks,-1.e30).reshape(-1,keys//256,256)
                maxlog=shaped.amax(-1)
                prob=(shaped-maxlog[:,:,None]).exp().masked_fill_(~masks.view_as(shaped),0.)
                combine=(maxlog-maxlog.amax(1,keepdim=True)).exp()
                fallback=torch.einsum("rsk,skd->rsd",prob.bfloat16().float(),
                                      v[kv].float().view(-1,256,width))
                ref[selected_rows]=(fallback*combine[:,:,None]).sum(1)/(prob.sum(2)*combine).sum(1)[:,None]
            ref=ref.bfloat16().float()
            l2+=float((ref-out[lo:hi,head]).square().sum(dtype=torch.float64))
            norm+=float(ref.square().sum(dtype=torch.float64))
        loss.append(l2)
        amplitudes.append(norm)
        if (head+1)%8==0:
            print("SAME_COMPACT_REFERENCE_HEADS",head+1,flush=True)
    headwise=[math.sqrt(e/s) for e,s in zip(loss,amplitudes)]
    return dict(contract="ew16_interp_fp16pv" if use_half else "ew16_32_fp16pv", l2=math.sqrt(sum(loss)/sum(amplitudes)),max_head_l2=max(headwise),
                head_l2=headwise,checked_values=out.numel())


def main():
    root = Path(__file__).resolve().parent
    torch.set_num_threads(6)
    results = {}
    paths=sorted((root / "live-tensors").glob("tail-layer-*.pt"))
    assert {0,47} <= {int(p.stem.rsplit("-",1)[1]) for p in paths},paths
    for path in paths:
        layer=int(path.stem.rsplit("-",1)[1])
        state = torch.load(path, map_location="cpu", weights_only=True)
        check = compare_compact(state)
        assert check["checked_values"] == 33554432, check
        assert check["l2"] < .01 and check["max_head_l2"] < .01, (layer, check)
        assert state["q"].dtype == state["k"].dtype == torch.int8
        assert state["qs"].dtype == state["ks"].dtype == torch.float32
        assert state["v"].dtype == state["output"].dtype == torch.bfloat16
        check["repaired_tiles"] = sum(len(rows) for _, rows in state["repair_plan"])
        results[layer] = check
        print("LIVE_PYTORCH", layer, json.dumps(check), flush=True)
    (root / "results" / "relative-l2.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
