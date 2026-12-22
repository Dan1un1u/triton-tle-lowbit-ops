"""Same process crossover of Python and typed graph argument dispatch.

The binding is optional and only used for the single-sequence C8 ABI. The 48
task updates and 48 completion events per generated token are left intact.
"""
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


RUNTIME = '''
        if self.mode == "typed":
            if self.typed_signature is not self.plan:
                import pv_fia
                assert fia.fusion_inner_precise == 1
                self.typed_plan = pv_fia.Plan(args,fia.fusion_table)
                self.typed_signature = self.plan
            with torch.npu.stream(stream):
                self.typed_plan.update(args,stream,handles,events,update_begin,update_end)
            self.typed_steps += 1
            return
'''


TRIAL = '''
    report["host_modes"] = ["arg_cache", "typed"]
    report["host_profile"] = {}
    report["host_natural"] = {}
    for idx, host in enumerate(report["host_modes"]):
        before = get_test_workers(host)
        enable(engine,"flagos_select_pv","guard")
        obj = run(candidate,"pv-guard-nat-"+host)
        validate("guard")
        after = sorted(get_workers(engine, "flagos_host_decode_status"), key=lambda w:w["rank"])
        check_host(before,after,host)
        report["host_natural"][host] = metrics(obj)
        write(output,report)
    assert len({x["output_token_sha256"] for x in report["host_natural"].values()})==1
    for host in report["host_modes"]:
        call("guard", "pv-guard-audit-"+host, audit=True, host=host)
        enable(engine, "flagos_host_update_trace", True)
        observed = call("guard", "pv-guard-profile-"+host, host=host)
        updates = engine.collective_rpc("flagos_host_update_trace",timeout=90,args=(False,))
        assert sorted(x["rank"] for x in updates)==[0,1]
        assert all(127<=len(x["updates"])<=128 for x in updates)
        report["host_profile"][host]={"steps":updates, "row":observed}
        write(output,report)
    for target,count in (("warmups",2),("samples",16)):
        for i in range(count):
            order=report["host_modes"][::(-1)**(i%2)]
            pair={"order":order}
            for host in order:
                pair[host]=call("guard",f"pv-guard-{target}-{i}-{host}",host=host)
            report[target].append(pair)
            print("FUSION_HOST",target,i,[round(pair[k]["decode_s"]*1000,3) for k in report["host_modes"]],flush=True)
            write(output,report)
'''

CHECK = '''
    def check_host(left,right,host):
        for a,b in zip(left,right,strict=True):
            assert a["rank"] == b["rank"]
            assert b["graph_fallbacks"] == a["graph_fallbacks"]
            assert b["graph_calls"]-a["graph_calls"] == 127
            assert b["typed_steps"]-a["typed_steps"] == (127 if host=="typed" else 0)

'''


def install(m,stage,bench,study,cfg):
    folder = study.fia.resolve(strict=True)
    lib = folder/"pv_fia.so"
    assert lib.is_file()
    assert (folder/"source.sha256").read_text().split()[0] == m.digest(HERE/"fia_bind.cpp")
    shutil.copyfile(lib,stage/"pv_fia.so")
    assert m.digest(stage/"pv_fia.so") == m.digest(lib)
    cfg["fia"] = {"so":m.digest(lib),"source":m.digest(HERE/"fia_bind.cpp"),"trial":study.fia_trial}
    overlay=stage/"c8_vllm_overlay.py"
    assert 'kwargs["inner_precise"] = 1' in overlay.read_text()
    assert 'kwargs["block_table"] = logical_table' in overlay.read_text()
    line='    fia.out = with_precision(module.npu_fused_infer_attention_score.out)'
    m.replace_once(overlay,line,line+"\n    fia.fusion_table = logical_table\n    fia.fusion_inner_precise = 1")
    host=stage/"decode_host_compat.py"
    m.replace_once(host, "self.fallbacks = Counter()",
                   "self.fallbacks = Counter()\n        self.typed_signature = None\n        self.typed_steps = 0")
    m.replace_once(host, '        update_end = torch.npu.graph_task_update_end\n',
                   '        update_end = torch.npu.graph_task_update_end\n'+RUNTIME)
    m.replace_once(host, '("stock", "arg_cache", "rank_affinity", "verify")',
                   '("stock", "arg_cache", "rank_affinity", "verify", "typed")')
    m.replace_once(host,'{"arg_cache": "cache", "verify": "verify"}',
                   '{"arg_cache": "cache", "verify": "verify", "typed": "typed"}')
    m.replace_once(host,'graph_calls=self.graph.calls,','graph_calls=self.graph.calls, typed_steps=self.graph.typed_steps,')
    compile(host.read_text(),str(host),"exec")
    key='    def call(mode, label, audit=False):'
    m.replace_once(bench,key,CHECK+'    def call(mode, label, audit=False, host=None):')
    m.replace_once(bench,'        state = get_test_workers("arg_cache")',
                   '        host = host or ("typed" if mode=="guard" else "arg_cache")\n'
                   '        state = get_test_workers(host)')
    m.replace_once(bench,'        for i, (before, after) in enumerate(zip(state, end, strict=True)):',
                   '        check_host(state,end,host)\n'
                   '        for i, (before, after) in enumerate(zip(state, end, strict=True)):')
    if study.fia_trial:
        t=bench.read_text()
        start=t.index('    for mode in modes:\n        call(mode, f"pv-{mode}-audit", audit=True)')
        end=t.index('    report["kv_after"]',start)
        if study.fia_stability:
            import host_stability
            m.replace_once(bench,t[start:end],host_stability.START)
            cfg["fia"]["diagnostic"] = "host_stability"
        else:
            m.replace_once(bench,t[start:end],TRIAL)
        if study.fia_documents:
            import host_pair
            host_pair.install(m,stage,bench,cfg,study)
    if study.part:
        m.replace_once(bench,'                before = get_test_workers("arg_cache")',
                       '                before = get_test_workers("typed" if mode=="guard" else "arg_cache")')
        m.replace_once(bench,'                    assert right["graph_calls"] - left["graph_calls"] == 127',
                       '                    assert right["typed_steps"] - left["typed_steps"] == (127 if mode=="guard" else 0)\n'
                       '                    assert right["graph_calls"] - left["graph_calls"] == 127')
