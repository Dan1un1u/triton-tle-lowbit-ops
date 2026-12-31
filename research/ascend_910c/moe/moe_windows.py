"""Measure both Decode graphs in the same private engine after timing has finished."""
from pathlib import Path


def order(name):
    return ("parent",name,name,"parent")


def measure(engine,plan,request):
    from bench_profile_32k import enable,get_workers
    records=[]
    for raw,repeats in ((False,4),(True,1)):
        for i,arm in enumerate(order(plan["candidate"])*repeats):
            enable(engine,"flagos_start_decode_telemetry",raw)
            meta=request(arm,f"window-{int(raw)}-{i}")
            workers=sorted(get_workers(engine,"flagos_finish_decode_telemetry"),key=lambda w:w["rank"])
            assert len(workers)==2 and all(len(w["steps"])==127 and w["trace"]==raw for w in workers)
            if raw:
                # Workers are idle here and own only this run's /result directory.
                root=Path("/result")
                dest=root/f"window-{i}"
                dest.mkdir(exist_ok=False)
                (root/"traces").rename(dest/"traces")
            records.append(dict(arm=arm,index=i,raw=raw,request=meta,endpoints=workers))
            print("MOE_WINDOW",arm,int(raw),i,flush=True)
    return records


def export():
    from torch_npu.profiler.profiler import analyse
    for i in range(4):
        root=Path("/result")/f"window-{i}"/"traces"/"optimized"
        for rank in (0,1):
            for step in (9,57,105):
                path,=(root/f"rank{rank}"/f"step{step}").glob("*_ascend_pt")
                folder=path/"ASCEND_PROFILER_OUTPUT"
                kernels=folder/"kernel_details.csv"
                if not kernels.exists():
                    analyse(profiler_path=str(path),max_process_number=2,export_type=["text"])
                assert kernels.stat().st_size>256 and len(list(folder.glob("ascend_pytorch_profiler*.db")))==1


if __name__=="__main__":
    export()
