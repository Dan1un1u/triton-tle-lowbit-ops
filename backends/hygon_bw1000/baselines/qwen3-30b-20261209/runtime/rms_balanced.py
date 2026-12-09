"""Review six fresh FP16 RMSNorm fixtures on a balanced, one-kernel graph schedule."""

import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import random
import statistics as stats

import torch
import triton

from bench_five import capture, validate
from native_row_probe import checked_launch
from rms_timing_boundary_probe import EPS, ROWS, arms, data, entries


BURST = 16


def native_entry(path, function):
    library=ctypes.CDLL(str(path))
    entry=getattr(library,function)
    entry.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int,ctypes.c_float,ctypes.c_void_p,ctypes.c_int]
    entry.restype=ctypes.c_int
    return entry


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rounds",type=int,default=101)
    parser.add_argument("--seed",type=int,default=532933)
    parser.add_argument("--variant",choices=("all","original","compact3","compact4"),default="all")
    args=parser.parse_args()
    torch.set_num_threads(4)
    assert torch.cuda.device_count()==1 and triton.runtime.driver.active.get_current_target().arch=="gfx936"
    root=args.out.parent
    base=entries(root)
    definitions={
        "original":("libbw1000-rms-wave-epilogue.so","bw1000_rms_wave_epilogue",8),
        "compact3":("libbw1000-rms-wave-compact.so","bw1000_rms_wave_compact",3),
        "compact4":("libbw1000-rms-wave-compact.so","bw1000_rms_wave_compact",4),
    }
    if args.variant!="all":
        definitions={args.variant:definitions[args.variant]}
    calls={k:(native_entry(root/name,function),config) for k,(name,function,config) in definitions.items()}
    names=["fp16",*calls]
    report=dict(seed=args.seed,rounds=args.rounds,burst=BURST,profiler=False,shape=[8192,2048],
                single_kernel_replay=True,counts={},
                binary_sha256={k:hashlib.sha256((root/v[0]).read_bytes()).hexdigest() for k,v in definitions.items()},
                fixtures={})
    fixtures=[data(torch.Generator().manual_seed(args.seed+9901*i)) for i in range(6)]
    graphs=[]
    for i,fixture in enumerate(fixtures):
        x,gain,y,ref=fixture
        src=(x,gain,y)
        selected=arms(fixture,base)
        functions={"fp16":selected["fp16"]}
        l2={}
        for name,(entry,cfg) in calls.items():
            def launch(e=entry,c=cfg,arr=src):
                return checked_launch(e,arr,ROWS,EPS,c)
            l2[name]=validate(f"{name} fixture {i}",launch(),ref)
            if torch.count_nonzero(y[0]).item():
                raise RuntimeError("All-zero row must produce an all-zero row")
            functions[name]=launch
        graphs_i={name:capture(fn)[0] for name,fn in functions.items()}
        for graph in graphs_i.values():
            graph.replay()
        graphs.append(graphs_i)
        report["fixtures"][str(i)]=dict(relative_l2=l2,elements=x.numel(),wall_us={k:[] for k in names})
    torch.cuda.synchronize()
    begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    pseudo=random.Random(args.seed)
    fixtures_order=list(range(len(fixtures)))
    for turn in range(args.rounds):
        pseudo.shuffle(fixtures_order)
        for i in fixtures_order:
            shift=(turn+i)%len(names)
            order=names[shift:]+names[:shift]
            if turn//len(names)%2:
                order=order[::-1]
            for key in order:
                graph=graphs[i][key]
                begin.record()
                for _ in range(BURST):
                    graph.replay()
                end.record()
                end.synchronize()
                report["fixtures"][str(i)]["wall_us"][key].append(begin.elapsed_time(end)*1000/BURST)
    for fi,fixture in report["fixtures"].items():
        measurements=fixture["wall_us"]
        latency={key:stats.median(values) for key,values in measurements.items()}
        ratio={key:latency["fp16"]/latency[key] for key in calls}
        low={key:sum(x>latency[key]+2 for x in values) for key,values in measurements.items()}
        fixture["median_us"]=latency
        fixture["ratio"]=ratio
        fixture["above_median_plus_2us"]=low
        print("RMS_BALANCED",fi,latency,ratio,low,flush=True)
    report["counts"]={key:sum(v["ratio"][key]>=1.2 for v in report["fixtures"].values()) for key in calls}
    args.out.write_text(json.dumps(report,indent=2)+"\n")
    print("RMS_BALANCED_GATE",report["counts"],flush=True)


if __name__=="__main__":
    main()
