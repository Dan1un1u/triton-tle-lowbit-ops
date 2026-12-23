"""Separate capture for C8 Prefill and graph Decode, after warmup."""
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent

TRACE = '''
    # No timing samples are taken from this instrumented process.
    call('guard','pv-guard-check',audit=True)
    report['warmups'] = [call('guard','pv-guard-warmup')]
    report['samples'] = []
    report['profile_host_mode'] = 'typed' if pv_cfg.get('verified_host') else 'arg_cache'
    write(output,report)
    def run_trace(label, instrument_lanes=False):
        assert not instrument_lanes
        obj = call('guard','pv-guard-'+label)
        report['trace_proof'] = obj['pv_workers']
        if pv_cfg.get('verified_host'):
            assert obj['host_proof']==[[0,127,127],[1,127,127]]
            report['trace_host_proof']=obj['host_proof']
        return obj
    report['device_trace'] = collect(engine,run_trace,True)
    report['kv_after'] = fixed_tables("check")
    assert report["kv_after"] == report["kv_install"]
    report["completed"] = True
    write(output,report)
    print('FUSION_TRACE_DONE', flush=True)
    return
'''


def patch(m, stage, bench, cfg):
    assert cfg.get("fixed_kv")
    cfg["trace_only"]=True
    key='    for mode in modes:\n        call(mode, f"pv-{mode}-audit", audit=True)'
    text=bench.read_text()
    start=text.index(key)
    end=text.index('\n\nif __name__',start)
    m.replace_once(bench,text[start:end],TRACE)
    shutil.copyfile(HERE/"model_trace.py",stage/"fusion_export.py")
    m.replace_once(stage/"run.sh",'    if [[ "$FLAGOS_32K_TRACE" == 1 ]]; then\n        python3 -u /mid-ab/export_c8_vllm_32k.py /result /result/c8-trace.json || true',
                   '    if [[ "$benchmark_status" == 0 ]]; then\n        python3 -u /mid-ab/fusion_export.py || benchmark_status=$?')


def export():
    from torch_npu.profiler.profiler import analyse
    root=Path("/result")
    for rank in (0,1):
        ds=[root/"prefill-traces"/f"rank{rank}"/"chunk1"]
        ds += [root/"traces"/"optimized"/f"rank{rank}"/f"step{step}" for step in (9,57,105)]
        for d in ds:
            p,=list(d.glob("*_ascend_pt"))
            csv=p/"ASCEND_PROFILER_OUTPUT"/"kernel_details.csv"
            if not csv.exists():
                analyse(profiler_path=str(p),max_process_number=2,export_type=["text"])
            assert csv.stat().st_size > 256
            print("TRACE_CSV",csv,flush=True)


if __name__=="__main__":
    export()
