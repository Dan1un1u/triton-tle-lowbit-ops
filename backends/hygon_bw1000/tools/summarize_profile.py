"""Reduce BW1000 device traces to the model components used in the report."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path


GROUPS = ("attention","cache_quant","projection","moe","swiglu","rmsnorm","routing","rope","output","other")
ARMS = ("bf16","w8a8","portable")
PHASES = ("prefill","decode")

# Slots in a portable decoder layer. The template is checked against every layer
# and against the observed order of all 127 replays before assigning these.
PORTABLE_SLOTS = (
    "rmsnorm","projection","rmsnorm","rmsnorm","rope",
    "cache_quant","cache_quant","cache_quant","attention","attention",
    *("cache_quant",)*11,
    "projection","rmsnorm","routing","routing","moe","swiglu","moe",
    *("routing",)*5,
)
W8A8_SLOTS = (
    "rmsnorm","cache_quant","projection","rmsnorm","rmsnorm","rope","cache_quant",
    "attention","attention","cache_quant","projection","rmsnorm","routing","routing","routing",
    "cache_quant","moe","swiglu","cache_quant","moe","routing",
)
W8A8_ANCHORS = {
    1:"_per_token_quant_int8",2:"cijk_",3:"rmsnorm_forward",4:"rmsnorm_forward",
    5:"rotary_embedding",6:"reshape_and_cache",7:"paged_attention_kernel",8:"paged_attention_combine",
    9:"_per_token_quant_int8",10:"cijk_",11:"fused_add_rms",12:"cijk_",13:"topkgatingsoftmax",
    14:"moesorting",15:"_per_token_quant_int8",16:"marlin_hip_nt_decode_up",
    17:"activation_and_mul",18:"_per_token_quant_int8",19:"marlin_hip_nt_decode_down",20:"moe_sum",
}

BF16_SLOTS = (
    "rmsnorm","projection","rmsnorm","rmsnorm","rope",
    "cache_quant","attention","attention","projection","rmsnorm",
    "routing","routing","routing","moe","swiglu","moe","routing",
)
BF16_ANCHORS = {
    1:"cijk_",2:"rmsnorm_forward",3:"rmsnorm_forward",4:"rotary_embedding",
    5:"reshape_and_cache",6:"paged_attention_kernel",7:"paged_attention_combine",
    8:"cijk_",9:"fused_add_rms",10:"cijk_",11:"topkgatingsoftmax",12:"moesorting",
    13:"moe_w16a16",14:"activation_and_mul",15:"moe_w16a16",16:"moe_sum",
}

PORTABLE_ANCHORS = {
    0:"_rmsnorm",1:"_scaled_gemm",2:"_rmsnorm_heads",3:"_rmsnorm_heads",
    5:"_quantize_token_heads",6:"_quantize_token_heads",7:"_quantize_token_heads",
    8:"_attention",9:"_merge_attention",21:"_scaled_gemm",22:"_rmsnorm",
    25:"_indexed_expert_gemm",26:"_swiglu_int8",27:"_indexed_expert_gemm",
}


def any_name(name, parts):
    return any(part in name for part in parts)


def group(row, arm):
    name = row["name"].lower()
    scopes = set(row.get("scopes", ()))
    if "lm_head" in scopes or "sampling" in scopes:
        return "output"
    if "swiglu" in scopes or any_name(name, ("swiglu", "silu_and_mul", "silumultiply", "silu_mul", "activation_and_mul_kernel")):
        return "swiglu"
    if "rmsnorm" in scopes or any_name(name, ("rmsnorm", "rms_norm", "rmsnorm2d", "rms_norm2d", "fused_add_rms")):
        return "rmsnorm"
    if "rope" in scopes or any_name(name, ("rotary_embedding", "rotary_kernel", "rope_fwd")):
        return "rope"
    if scopes.intersection({"kv_update","attention_quant","projection_quant"}) or any_name(name, (
        "_quantize_token_heads", "reshape_and_cache", "kv_cache_update", "cache_write", "merge_kv_cache",
        "scaled_int8_quant", "dynamic_per_token_scaled_quant", "per_token_quant", "dynamic_per_token_quant",
        "dynamic_scaled_int8_quant", "copy_kv", "quantize_int8", "per_tensor_quant_kernel",
    )):
        return "cache_quant"
    if "routing" in scopes or any_name(name, (
        "topkgatingsoftmax", "topksoftmax", "topk_softmax", "moe_align_block_size",
        "moe_sorting", "moesorting", "moe_sum", "topk_sigmoid", "_expert_ends", "sum_moe",
    )):
        return "routing"
    if any_name(name, (
        "_attention", "flashattn", "flash_attn", "flash_fwd", "fmha", "paged_attention",
        "mha_fwd", "mha_decode", "multihead_attention", "splitkv",
    )):
        return "attention"
    if "attention" in scopes:
        return "attention" if row["cat"]=="kernel" else "cache_quant"
    if "projection" in scopes or name == "_scaled_gemm":
        return "projection"
    if "moe_matmul" in scopes or any_name(name, (
        "_grouped_scaled_gemm", "_indexed_expert_gemm", "fmoe", "moe_w16a16", "moe_w8a8", "fused_moe",
        "fused_gemm_moe", "moematmul", "marlin_moe", "gemm_moe", "moe_gemm",
    )):
        return "moe"
    if scopes.intersection({"moe_core","moe_dispatch"}):
        if arm=="portable" or "fillfunctor" in name:
            return "routing"
        return "moe"
    if name.startswith(("cijk_","cij_")) or any_name(name, ("aiter_gemm", "gemm_a8w8", "gemm_int8")):
        return "projection"
    return "other"


def portable_graph(details):
    graph=details["graph"]
    if details["same_layout_replays"] != 127 or len(graph) != 1587:
        raise RuntimeError("Unexpected portable decoder graph geometry")
    chosen=["other","other"]
    for layer in range(48):
        actual=graph[2+33*layer:2+33*(layer+1)]
        for offset,name in PORTABLE_ANCHORS.items():
            if actual[offset]["name"] != name:
                raise RuntimeError(f"Layer {layer} graph anchor {offset} failed: {actual[offset]['name']}")
        assert "rotary_embedding" in actual[4]["name"] and "topkGatingSoftmax" in actual[24]["name"]
        chosen.extend(PORTABLE_SLOTS)
    if graph[-1]["name"] != "_rmsnorm" or len(chosen)+1 != len(graph):
        raise RuntimeError("Missing final RMSNorm")
    return zip((*chosen,"rmsnorm"),graph)


def native_graph(details, slots, anchors):
    graph=details["graph"]
    width=len(slots)
    if details["same_layout_replays"] != 127 or len(graph) != width*48+3:
        raise RuntimeError("Unexpected vendor decoder graph geometry")
    chosen=["other","other"]
    for layer in range(48):
        actual=graph[2+width*layer:2+width*(layer+1)]
        for offset,part in anchors.items():
            if part not in actual[offset]["name"].lower():
                raise RuntimeError(f"Layer {layer} graph anchor {offset} did not match: {actual[offset]['name']}")
        assert any(norm in actual[0]["name"].lower() for norm in ("rmsnorm_forward","fused_add_rms"))
        chosen.extend(slots)
    assert "fused_add_rms" in graph[-1]["name"] and len(chosen)+1 == len(graph)
    return zip((*chosen,"rmsnorm"),graph)


def decode_quant_detail(details, arm):
    graph=details["graph"]
    width={"bf16":17,"w8a8":21,"portable":33}[arm]
    offsets={
        "bf16": {"kv_write":[5]},
        "w8a8": {"kv_write":[6],"qkv_quant":[1],"o_proj_quant":[9],"expert_quant":[15,18]},
        "portable": {"kv_write":[5,6],"q_quant":[7],"o_proj_quant":list(range(10,21))},
    }[arm]
    return {name:sum(graph[2+width*layer+offset]["ms"] for layer in range(48) for offset in indices)
            for name,indices in offsets.items()}


def phase_summary(scan, arm, phase, details):
    stats=scan["phase_stats"][phase]
    source=scan["signatures"][phase]
    milliseconds=Counter()
    calls=Counter()
    unassigned=Counter()
    graph_scope_ms=Counter()
    graph_scope_n=Counter()
    patterns={"bf16":(BF16_SLOTS,BF16_ANCHORS),"w8a8":(W8A8_SLOTS,W8A8_ANCHORS)}
    if phase=="decode":
        nodes=portable_graph(details) if arm=="portable" else native_graph(details,*patterns[arm])
        for category,row in nodes:
            milliseconds[category]+=row["ms"]
            calls[category]+=row["count"]
            graph_scope_ms[(row["name"],row["cat"])]+=row["ms"]
            graph_scope_n[(row["name"],row["cat"])]+=row["count"]
    for row in source:
        ms,n=row["ms"],row["n"]
        if not row["scopes"]:
            key=(row["name"],row["cat"])
            ms-=graph_scope_ms.pop(key,0)
            n-=graph_scope_n.pop(key,0)
        if ms < -1e-5 or n < 0:
            raise RuntimeError(f"Graph/source attribution mismatch: {arm} {phase} {row['name']}")
        if n == 0:
            continue
        category=group(row,arm)
        milliseconds[category]+=ms
        calls[category]+=n
        if category=="other":
            unassigned[row["name"]]+=ms
    if graph_scope_ms:
        raise RuntimeError(f"Missing graph signatures in the raw trace {arm} {phase}")
    total=sum(milliseconds.values())
    if abs(total-stats["device_sum_ms"]) > 0.01:
        raise RuntimeError(f"Non-closing profile sum for {arm} {phase}: {total}, {stats['device_sum_ms']}")
    return dict(**{k:v for k,v in stats.items() if k!="annotation_scopes"},
                classified_ms={k:milliseconds[k] for k in GROUPS},
                share_pct={k:100*milliseconds[k]/total for k in GROUPS},
                calls={k:calls[k] for k in GROUPS},
                other_top=unassigned.most_common(6))


def report(root, arms, frozen_portable):
    result={"arms":{}}
    for arm in arms:
        logged=json.loads((root/f"{arm}.profile.json").read_text())
        scan=json.loads((root/f"{arm}.scan.json").read_text())
        details=json.loads((root/f"{arm}.details.json").read_text()) if (root/f"{arm}.details.json").exists() else None
        audit=logged["profiled"]["audit"]
        assert logged["complete"] and logged["graph_mode"]=="FULL_DECODE_ONLY"
        assert audit["graph_replays"]==127 and [n for n in audit["scheduled_items"] if n>1]==[8192]*4
        assert scan["phase_stats"]["decode"]["device_graph_replays"]==127
        if arm=="bf16":
            assert logged["aiter_verify"]==dict(prefill=192,decode=48)
        elif arm=="portable":
            assert logged["portable_capture"]["attention_online_softmax"]==48
            assert audit["portable_prefill"]["attention_online_softmax"]==192
        phases={phase:phase_summary(scan,arm,phase,details) for phase in PHASES}
        model=dict(phases=phases,
                   benchmark_median=frozen_portable["median"] if arm=="portable" else logged["original_median"],
                   profiled_metrics={k:v for k,v in logged["profiled"].items() if k!="audit"},
                   trace_graph_replays=127,
                   profile_scopes=logged["dispatch"]["profile_scopes"])
        if phases["prefill"]["calls"]["attention"] != 192 or phases["decode"]["calls"]["attention"] != 2*127*48:
            raise RuntimeError(f"Incomplete {arm} Attention traces")
        if details is not None:
            model["decode_quant_ms"]=decode_quant_detail(details,arm)
            evidence=[]
            for n,raw in enumerate(details["prefill_chunks"],1):
                items=Counter()
                for row in raw["signatures"]:
                    items[group(row,arm)]+=row["ms"]
                evidence.append(dict(kv_tokens=n*8192, active_ms=raw["gpu_ms"], attention_ms=items["attention"],
                                     cache_quant_ms=items["cache_quant"]))
            model["prefill_chunks"]=evidence
        result["arms"][arm]=model
    return result


def main():
    p=ArgumentParser()
    p.add_argument("--work",type=Path,default=Path("."))
    p.add_argument("--portable-benchmark",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("arms",nargs="+",choices=ARMS)
    args=p.parse_args()
    orig=json.loads(args.portable_benchmark.read_text())
    data=report(args.work,args.arms,orig)
    args.output.write_text(json.dumps(data,indent=2)+"\n")
    for arm,res in data["arms"].items():
        print(arm)
        for phase,entry in res["phases"].items():
            print(phase,round(entry["device_sum_ms"],3),{k:round(v,3) for k,v in entry["classified_ms"].items()})


if __name__=="__main__":
    main()