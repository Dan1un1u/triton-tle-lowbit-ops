"""Within-process Decode KV comparison, keeping Prefill and arg_cache fixed.

Build each down graph once. Graph and argument handles are switched outside
the measured request. Reverse capture order in a second fresh process.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
from textwrap import indent

from score import check_cfg, read, pointer
from quality_matrix import signature

ROUTES = ("triton", "vector")
CHANGE = '''
    def flagos_writer_graph(self, label):
        from vllm_ascend.compilation import acl_graph
        assert label in self._writer_graphs
        self._flagos_pair_graphs["down"] = saved = self._writer_graphs[label]
        state = self.flagos_pair_select_graph("down")
        assert self.model_runner.model.concrete_aclgraph_entries is saved[0]
        assert acl_graph.get_graph_params() is saved[1]
        assert self.model_runner.model.graph_pool is saved[2]
        assert self._native_down.enabled
        return dict(state,writer=label)

'''

TRIAL = '''
    routes=("triton","vector")
    def select_writer(tag):
        result=engine.collective_rpc("flagos_writer_graph",timeout=90,args=(tag,))
        assert sorted(r["rank"] for r in result)==[0,1]
        assert all(r["graph"]=="down" and r["entries"]==1 and r["writer"]==tag for r in result)

    for tag in routes:
        select_writer(tag)
        call("guard", f"pv-guard-audit-{tag}", audit=True)
    report["free_output"]=[]
    for key,count in (("warmups",2),("samples",24),("free_output",12)):
        for i in range(count):
            order=routes[::1 if i%2==0 else -1]
            pair={"order":order}
            for tag in order:
                select_writer(tag)
                pair[tag]=call("guard", f"pv-guard-{key}-{i}-{tag}",free=key=="free_output")
            report[key].append(pair)
            print("FUSION_WRITE_PAIR", key, i,
                  [round(pair[m]["decode_s"]*1000,3) for m in routes],flush=True)
            write(output,report)
'''


def install(m, bench, cfg, first):
    text = bench.read_text()
    left = text.index('        model.concrete_aclgraph_entries = {}',
                      text.index('    def flagos_build_native_down_ab('))
    right = text.index('        return dict(report, reduction_calls=',left)
    section = text[left:right]
    assert section.count("used_bytes = runner.capture_model()") == 1
    order = ROUTES if first=="triton" else ROUTES[::-1]
    cfg["writer_trial"] = list(order)
    new = section.replace('        assert not token_runtime.captures\n','')
    new = new.replace("token_runtime.down_capture = True", 'token_runtime.down_capture = route == "vector"')
    new = new.replace('assert len(token_runtime.captures) == 48, len(token_runtime.captures)',
                      'assert len(token_runtime.captures) - start_count == 48 * (route=="vector")')
    new = new.replace('assert reducer.calls == {"native": 97, "direct": 97, "down": 97}, reducer.calls',
                      'assert reducer.calls["down"]-reductions == 97')
    old = (
        '        import token_runtime\n'
        '        self._writer_graphs={}\n'
        '        assert not token_runtime.captures\n'
        f'        for route in {order!r}:\n'
        '            start_count=len(token_runtime.captures)\n'
        '            reductions=reducer.calls["down"]\n'
        '            self._native_down.captured = 0\n'
        + indent(new,"    ") +
        '            self._writer_graphs[route] = self._flagos_pair_graphs["down"]\n'
        '        assert reducer.calls=={"native":97,"direct":97,"down":194}\n'
        '        left,right=self._writer_graphs.values()\n'
        '        assert all(left[0][k].aclgraph is not right[0][k].aclgraph for k in base)\n'
        '        assert left[1] is not right[1]\n'
        '        self._flagos_pair_graphs["down"]=self._writer_graphs["vector"]\n')
    m.replace_once(bench, section, old)
    method='    def flagos_token_proof(self):'
    m.replace_once(bench,method,CHANGE+method)
    text=bench.read_text()
    start=text.index('    for mode in modes:\n        call(mode, f"pv-{mode}-audit", audit=True)')
    end=text.index('    report["kv_after"]',start)
    m.replace_once(bench,text[start:end],TRIAL)
    compile(bench.read_text(),str(bench),"exec")


def estimate(values,n=5000):
    rng=random.Random(968)
    boot=sorted(median(rng.choices(values,k=len(values))) for _ in range(n))
    return dict(paired_ms=median(values),positive=sum(v>0 for v in values),
                interval=[boot[int(n*.025)],boot[int(n*.975)-1]])


def audit(path,board):
    data=read(path)
    model=check_cfg(data,board)
    assert data["completed"] and data["decode_graph_for_both_arms"]=="down"
    assert len(data["graph_pair"])==2 and data["host_modes"]==["arg_cache"]
    assert all(h["reduction_calls"]["down"]==194 for h in data["graph_pair"])
    assert data["pv"]["value_writer"]["variant"]=="128_0" and data["pv"]["token_writer"]["binary"]
    assert not data["pv"]["token_writer"].get("debug")
    result=dict(board=board,config=signature(data),source=sha256(path.read_bytes()).hexdigest(),
                model=model,capture=data["pv"]["writer_trial"])
    for field,n in [("samples",24),("free_output",12)]:
        entries=data[field]
        assert len(entries)==n
        equal=0
        samples={r:[] for r in ROUTES}
        for i,item in enumerate(entries):
            assert tuple(item["order"])==ROUTES[::1 if i%2==0 else -1]
            equal+=len({item[r]["output_token_sha256"] for r in ROUTES})==1
            for r in ROUTES:
                record=item[r]
                assert record["decode_graph_replays"]==127
                assert all(z["mode"]=="guard" and len(z["hits"])==144 and z["v_layers"]==48
                           for z in record["pv_workers"])
                if field=="samples":
                    assert sorted((z["rank"],z["replaced"]) for z in record["fixed_decode_workers"])==[(0,128),(1,128)]
                else:
                    assert not record["fixed_decode_workers"]
                samples[r].append([1000*record[t] for t in ("prefill_s","decode_s","wall_s")])
        assert field!="samples" or equal==n
        delta=[[a-b for a,b in zip(left,right)] for left,right in zip(*samples.values())]
        result[field]=dict(n=n,same_generated_ids=equal,saved=[estimate(x) for x in zip(*delta)],
                           time={r:list(map(median,zip(*v))) for r,v in samples.items()})
    return result


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Use assertions")
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",required=True,type=Path)
    parser.add_argument("--board",required=True,type=int)
    parser.add_argument("--labels",nargs=2,required=True)
    parser.add_argument("--save",type=Path,required=True)
    opts=parser.parse_args()
    studies=[audit(pointer(opts.output,label),opts.board) for label in opts.labels]
    assert studies[0]["source"]!=studies[1]["source"]
    assert studies[0]["config"]==studies[1]["config"]
    assert {tuple(r["capture"]) for r in studies}=={ROUTES,ROUTES[::-1]}
    opts.save.write_text(json.dumps(studies,indent=2,sort_keys=True,allow_nan=False)+"\n")
