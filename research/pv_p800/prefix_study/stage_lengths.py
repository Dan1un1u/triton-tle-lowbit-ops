"""Stage a variable prefix diagnostic next to a completed, immutable driver.

Keep the original 32K warm-up, launch and trajectory checks. New partial
requests have a separate audit. Only the driver and its length-dependent checks
are staged, not model, operator, worker dispatch, binary or schedule changes.
"""
from argparse import ArgumentParser
from pathlib import Path
import shutil


def replace(s, before, after):
    if s.count(before)!=1:
        raise RuntimeError(f"Unexpected benchmark version for {before}")
    return s.replace(before,after)


def dispatch_audit(code, worker):
    # Use independently observed scheduler chunks, never dispatch counts,
    # to set the expected number of layer calls.
    begin=code.index("def finish_request():")
    end=code.index("\ndef ",begin+1)
    audit=code[begin:end]
    assert audit.count("48 * 4")==5
    audit=replace(audit,"def finish_request():","def finish_request(prefix_blocks=4):\n    assert 1<=prefix_blocks<=4")
    audit=audit.replace("48 * 4","48 * prefix_blocks").replace("four Prefill chunks","scheduled Prefill chunks")
    w=replace(worker,"            counts = portable.finish_request()",'''            scheduled=[n for n in audit["scheduled_items"] if n>1]
            count=len(scheduled)
            assert 1<=count<=4 and scheduled==[8192]*count
            counts = portable.finish_request(count)''')
    w=replace(w,"assert fused == 192 and", "assert fused == 48 * count and")
    w=replace(w,"((192, 0), (0, 192)) or len(self._flagos_query_refs) != 8:",
              "((48*count, 0), (0, 48*count)) or len(self._flagos_query_refs) != 2*count:")
    return code[:begin]+audit+code[end:],w


def timeline(s):
    s=replace(s,'phase = f"P{index + 1}"',
              'self._prefix_blocks=index+1\n                phase = f"P{index + 1}"')
    s=replace(s,'assert index >= 4','assert index >= self._prefix_blocks >= 1')
    s=replace(s,'phase = f"D{index - 3:03d}"','phase = f"D{index - self._prefix_blocks + 1:03d}"')
    s=replace(s,'assert len(events) == 131 and [x[1] for x in events[:4]] == [8192]*4',
        'n=self._prefix_blocks\n        assert 1<=n<=4 and len(events)==n+127 and [x[1] for x in events[:n]]==[8192]*n')
    return replace(s,'for _, count, _ in events[4:]', 'for _, count, _ in events[n:]')


def trajectory(s):
    s=replace(s,'[CHUNK] * (INPUT_TOKENS // CHUNK):','[CHUNK] * (len(prompt) // CHUNK):')
    return replace(s,'Expected four {CHUNK}-token','Expected {len(prompt)//CHUNK} full {CHUNK}-token')


def main_driver(s, custom):
    if custom:
        end=s.index('        for index in range(args.repeats):',s.index('report["layout_proof"]'))
        s=s[:end]
        s=replace(s,'Path(__file__).with_name("p-origin-shift.json")',
                  '(Path(__file__).parent.parent/"p-origin-shift.json")')
        s=replace(s,'BinaryPath(__file__).parent / "long_variant"',
                  'BinaryPath(__file__).parent.parent / "long_variant"')
        s=replace(s,'        row["phase_event_ms"] = events[:4] +',
            '''        if len(prompt)!=INPUT_TOKENS:
            return lengths.event_rows(row,events,len(prompt))
        row["phase_event_ms"] = events[:4] +''')
        s=replace(s,'        row = paired_sample(index)\n',
            '''        row = paired_sample(index)
        if len(prompt)!=INPUT_TOKENS:
            return lengths.early(engine,rpc,row,len(prompt))
''')
        s=replace(s,'            (calls,)=rpc(engine, "configure_p800_long_stripes", "read")',
            '''            if len(prompt)!=INPUT_TOKENS:
                return lengths.history(engine,rpc,row,len(prompt))
            (calls,)=rpc(engine, "configure_p800_long_stripes", "read")''')
        s=replace(s,'            (sram_norm_calls,) = rpc(engine,"read_p800_sram_norm_codes")',
            '''            if len(prompt)!=INPUT_TOKENS:
                return lengths.route(engine,rpc,row,len(prompt),arm)
            (sram_norm_calls,) = rpc(engine,"read_p800_sram_norm_codes")''')
        s+='''
        def ask(ids,idx,route):
            nonlocal prompt
            prompt=ids
            return projection_sample(route,idx)
        lengths.measure(ask,report,args,prompt)
'''
    else:
        s=s[:s.index('    for group,rounds in ')]
        s+='''
    def ask(ids,idx,route):
        assert route=="official"
        assert rpc(engine,"prepare_timeline",False)==[0]
        row=sample_request(engine,ids,sampler,idx)
        (events,)=rpc(engine,"read_timeline")
        return lengths.event_rows(row,events,len(ids))
    ask(prompt,0,"official")
    lengths.measure(ask,report,args,prompt)
'''
    s=replace(s,'"prepare_timeline",False','"prepare_timeline",lengths.TRACE')
    return 'import length_driver as lengths\n'+s+'\nif __name__=="__main__":\n    main()\n'


def stage(work, arm, label):
    custom=arm=="portable"
    p=work if custom else work/"official"
    dest=work/label
    dest.mkdir()
    if custom:
        shutil.copytree(work/"shared",dest/"shared")
        backend=dest/"shared"/"backends"/"kunlun_p800"/"portable_runtime.py"
        worker="p800_chunk_profile_worker.py"
        runtime,w=dispatch_audit(backend.read_text(),(work/worker).read_text())
        for target,src in [(backend,runtime),(dest/worker,w)]:
            compile(src,str(target),"exec")
            target.write_text(src)
        shutil.copyfile(work/"causal-contexts.json",dest/"causal-contexts.json")
    for name,transform in [("timeline_worker.py",timeline),("p800_portable_progress.py",trajectory),
                           ("model_timeline.py" if custom else "model_timeline_official.py",
                            lambda code: main_driver(code,custom))]:
        data=transform((p/name).read_text())
        compile(data,name,"exec")
        (dest/name).write_text(data)
    shutil.copyfile(Path(__file__).with_name("length_driver.py"),dest/"length_driver.py")


if __name__=="__main__":
    a=ArgumentParser()
    a.add_argument("work",type=Path)
    a.add_argument("arm",choices=["portable","bf16","w8a8"])
    a.add_argument("label")
    args=a.parse_args()
    assert args.label.isidentifier() and args.label.startswith("length_")
    stage(args.work,args.arm,args.label)
