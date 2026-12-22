"""Keep the A table, or compare it with the probability-weighted V scale.

All per-document switching is strictly outside latency runs. Same parameters,
same captured graph, same KV allocation and identical kernel dispatch.
"""
from hashlib import sha256
import json
import shutil

import tables

PROJECTED = "daed2cd3a50a6fa972dd7a92d937fa22b7f405a792cb74de7f2dd55f040d7d79"


def validate(file):
    blob=file.read_bytes()
    assert sha256(blob).hexdigest()==PROJECTED
    obj=json.loads(blob)
    assert (obj["policy"],obj["capture"],obj["checkpoint"],obj["request"])==(
        "projected",tables.CAPTURE,tables.CHECKPOINT,tables.REQUEST)
    assert len(obj["rows"])==2 and all(len(rank)==48 for rank in obj["rows"])


def worker(paired):
    read_a=f'read_table("dev_scale.json","{tables.VALUE}","rows","quantized")'
    read_b=f'read_table("projected.json","{PROJECTED}","rows","quantized")'
    source=tables.WORKER
    assert source.count(read_a)==1
    source=source.replace(read_a,read_b)
    if paired:
        source=source.replace('assert command in ("install","check")',
                              'assert command in ("install","check","a_table","guard")')
        mark='            self._pv8_fixed_addresses = []'
        assert source.count(mark)==1
        source=source.replace(mark,'            self._v_tables={"guard":values,"a_table":'+read_a+'}\n'+mark)
        point='            assert ids==self._pv8_fixed_addresses[lid]'
        assert source.count(point)==1
        source=source.replace(point,'''            elif command in self._v_tables:
                row=self._v_tables[command][lid]
                with torch.inference_mode():
                    v.copy_(row)
                self._pv8_fixed_digests[lid][1]=sig(row)
'''+point)
    compile("class Worker:\n"+source,"scale_worker.py","exec")
    return source


def install(m,stage,bench,cfg,args):
    validate(args.projected)
    assert cfg["fixed_kv"]["scales"]==[tables.KEY,tables.VALUE]
    cfg["fixed_kv"]["scales"]=[tables.KEY,PROJECTED]
    cfg["projected"]=dict(source=tables.VALUE,selected=PROJECTED,paired=args.table_pair)
    shutil.copyfile(args.projected,stage/"projected.json")
    if not args.table_pair:
        return
    assert cfg["qa_modes"]==["guard"] and args.arms=="guard"
    cfg["qa_modes"]=["guard","a_table"]
    magic="            for mode in order:\n                enable(engine,'flagos_select_pv',mode)"
    m.replace_once(bench,magic,'''            for table_label in order:
                chosen=fixed_tables(table_label)
                mode="guard"
                enable(engine,'flagos_select_pv',mode)''')
    data=bench.read_text()
    a=data.index('            for table_label in order:')
    b=data.index("            report['retrieval'].append(result)",a)
    block=data[a:b]
    assert block.count("result[mode]")==2
    m.replace_once(bench,block,block.replace("result[mode]","result[table_label]")+'''
                assert fixed_tables("check")==chosen
                result[table_label]["installed"]=[w["tables"] for w in chosen]
''')
    m.replace_once(bench,'        report["kv_after"] = fixed_tables("check")',
                   '        assert fixed_tables("guard")==report["kv_install"]\n'
                   '        report["kv_after"] = fixed_tables("check")')


def proof(doc):
    cfg=doc["pv"]
    assert cfg["projected"]==dict(source=tables.VALUE,selected=PROJECTED,paired=True)
    initial=[w["tables"] for w in doc["kv_install"]]
    assert len(initial)==2 and doc["kv_after"]==doc["kv_install"]
    base=None
    for i,question in enumerate(doc["retrieval"]):
        assert question["order"]==["guard","a_table"][::1 if i%2==0 else -1]
        assert question["guard"]["installed"]==initial
        for name in ("guard","a_table"):
            row=question[name]
            assert row["calls"]==[144,144] and row["floating_calls"]==[24,24] and row["graph_replays"]==127
        alt=question["a_table"]["installed"]
        assert len(alt)==2
        assert all(k==j and v!=w for (k,v),(j,w) in zip(initial,alt))
        if base is None:
            base=alt
        assert alt==base
    assert base is not None
    return dict(initial=initial,control=base)
