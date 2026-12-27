"""Generate 128 greedy tokens; score only through the first EOS."""
from hashlib import sha256
import json
from pathlib import Path
import time
from statistics import mean

from length_driver import C,CONTEXTS,STEM,ROOT,METRICS,numbers
from p800_portable_progress import publish
from prefix_inputs import cases
from stage_eval import grade


def run(engine,args,rpc,report,prompt,ask):
    start=time.monotonic()
    assert report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    o=report["options"]
    assert o["max_num_batched_tokens"]==C and o["max_num_seqs"]==1
    assert o["block_size"]==128 and o["max_model_len"]==32896 and o["enable_chunked_prefill"]
    assert not o["enable_prefix_caching"] and not o["enforce_eager"]
    engine._p800_natural_sampling=True
    assert rpc(engine,"set_p800_natural_sampling",True)==[0]
    custom=args.arm=="portable"
    ref=json.loads(Path(__file__).with_name("qa_refs.json").read_bytes())
    doc=dict(board=sha256(report["device_uuid"].encode()).hexdigest()[:12],version=report["vllm"],
             mode=report["effective_graph_mode"],settings={k:o[k] for k in
             ("max_num_batched_tokens","max_num_seqs","block_size","max_model_len","dtype",
              "enable_prefix_caching","enforce_eager","tensor_parallel_size","async_scheduling",
              "num_gpu_blocks_override","enable_chunked_prefill")},
             panel=ref["panel"],arm=args.arm,done=False,warmups=[],results=[])
    key=None
    if custom:
        key=sha256((ROOT/"long_variant"/(STEM+".xpubin")).read_bytes()).hexdigest()
        if "decode_native_counts" in report:
            doc["decode_native_counts"]=report["decode_native_counts"]
        if "live_decode_capture" in report:
            doc["live_decode"]=report["live_decode_capture"]
        doc.update(k640=key,short=sha256((ROOT/"p800_critical_early_kv.xpubin").read_bytes()).hexdigest())
    else:
        doc["weight"]=report["native_dispatch"]["dense_probe"]["parameters"]["weight"]
        assert doc["weight"]==("torch.int8" if args.arm=="w8a8" else "torch.bfloat16")
    report["warmup"]=[]
    for j in (range(-4,0) if custom else range(2)):
        sample=ask(prompt,j)
        assert sample["audit"]["natural_sampling"] and len(sample.pop("natural_token_ids"))==128
        report["warmup"].append({"wall_s":sample["wall_s"]})
        doc["warmups"].append(sample["wall_s"])
    route="candidate" if custom else "official"
    for n in CONTEXTS:
        row=ask(prompt[:n],0)
        numbers(row,n,route,key,True)
        doc["warmups"].append(row["wall_s"])
    doc["preheat_s"]=time.monotonic()-start
    clock=time.monotonic()
    requests=cases(Path("/cases"),args.tokenizer,ref["panel"],set(ref["keys"]))
    for tok,idx,parent,item,h,count,kept in requests:
        n=len(item[1])
        row=ask(item[1],idx)
        record=numbers(row,n,route,key,True)
        assert record["forced"]==0 and all(record[k]>0 for k in METRICS)
        score=grade(tok,item,row["natural_token_ids"])
        score.pop("answer_sha",None)
        record.update(index=idx,domain=item[0],source=parent,input=h,required=count,source_tokens=kept,score=score)
        doc["results"].append(record)
        if len(doc["results"])%8==0:
            doc["elapsed_s"]=time.monotonic()-clock
            publish(args.output,doc)
            print("PREFIX_NATURAL",args.arm,len(doc["results"]),round(doc["elapsed_s"],2),flush=True)
    doc["elapsed_s"]=time.monotonic()-clock
    assert len(doc["results"])==4*ref["panel"]
    for n in CONTEXTS:
        rows=[r for r in doc["results"] if r["ctx"]==n]
        assert len(rows)==ref["panel"]
        print("PREFIX_QA",args.arm,n,sum(r["score"]["correct"] for r in rows),
              [round(mean(r[k] for r in rows),4) for k in METRICS],flush=True)
    doc["done"]=True
    publish(args.output,doc)
