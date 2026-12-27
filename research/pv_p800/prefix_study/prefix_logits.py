"""Untimed cross-binary proof. Force the same path; compare every logits row.

A trusted result requires equal physical page order as well as equal token
inputs. We keep no logits, prompt or physical page numbers in the export.
"""
from hashlib import sha256
from pathlib import Path
import json
import sys
import argparse
from length_driver import STEM,ROOT,CONTEXTS,C,schedule,numbers
from stage_lengths import replace


def worker_code(text):
    text=replace(text,'def begin_route_layout_audit(self, mode, slot):',
       'def begin_route_layout_audit(self, mode, slot, blocks=4):')
    text=replace(text,'        self._p800_audit_slot = slot',
       '        assert 1<=blocks<=4\n        self._audit_blocks=blocks\n        self._p800_audit_slot = slot')
    text=replace(text,'or len(pages) == 4:', 'or len(pages) == blocks:')
    text=replace(text,'        assert [len(p) for p in pages] == [64, 128, 192, 256, 257]',
       '''        n=self._audit_blocks
        assert [len(p) for p in pages] == [64*i for i in range(1,n+1)]+[n*64+1]''')
    text=replace(text,'len(set(order)) == 257 and', 'len(set(order)) == n*64+1 and')
    text=replace(text,'pages=len(order), page_order_sha256=key,',
       '''pages=len(order), active_quads=len({p//4 for p in order}),active_octets=len({p//8 for p in order}),
                    page_order_sha256=key,''')
    return text


def stage(trial,label):
    src=trial/"portable_timeline_worker.py"
    dest=trial/label
    name=dest/"model_timeline.py"
    updated=worker_code(src.read_text())
    new=replace(name.read_text(),"        lengths.measure(ask,report,args,prompt)",'''        from prefix_logits import prove
        prove(engine,ask,rpc,report,args,prompt)''')
    for f,t in ((dest/src.name,updated),(name,new),(dest/"prefix_logits.py",Path(__file__).read_text()),
                (dest/"stage_lengths.py",Path(__file__).with_name("stage_lengths.py").read_text())):
        compile(t,str(f),"exec")
        f.write_text(t)


def h(file):
    return sha256(file.read_bytes()).hexdigest()


def prove(engine,ask,rpc,report,args,prompt):
    from p800_portable_progress import token_hash,publish
    assert len(prompt)==4*C and args.arm=="portable"
    assert report["effective_graph_mode"]=="FULL_DECODE_ONLY"
    key=h(ROOT/"long_variant"/(STEM+".xpubin"))
    doc=dict(board=sha256(report["device_uuid"].encode()).hexdigest()[:12],
             k640=key,short=h(ROOT/"p800_critical_early_kv.xpubin"),rows=[],done=False)
    if "live_decode_capture" in report:
        doc["live_decode"]=report["live_decode_capture"]
    for j,n in schedule(args.repeats):
        # slot 0 clears the retained device reference on every new audit.
        assert rpc(engine,"begin_route_layout_audit","record",0,n//C)==[0]
        row=ask(prompt[:n],j,"candidate")
        record=numbers(row,n,"candidate",key)
        (check,)=rpc(engine,"finish_route_layout_audit")
        assert rpc(engine,"set_p800_logit_audit","disabled")==[0]
        assert check["pages"]==n//128+1 and check["logits"]["rows"]==128
        doc["rows"].append(dict(index=j,length=n,prompt=token_hash(prompt[:n]),
                            forced=record["forced"],graphs=record["graphs"],**check))
        print("PX_LOGITS",n,check["active_quads"],check["active_octets"],
              check["logits"]["full_logits_sha256"][:12],flush=True)
        publish(args.output,doc)
    doc["done"]=True
    publish(args.output,doc)


def compare(original,candidate):
    from score_lengths import inputs
    assert original["done"] and candidate["done"] and original["board"]==candidate["board"]
    assert len(original["rows"])==len(candidate["rows"])>0
    assert len(original["rows"])%4==0
    plan=list(schedule(len(original["rows"])//4))
    ids=inputs()
    for a,b,(r,n) in zip(original["rows"],candidate["rows"],plan):
        assert a["length"]==n and a["index"]==r and a["prompt"]==ids[str(n)]
        assert a["graphs"]==127 and a["forced"]==128
        assert a["pages"]==n//128+1 and a["logits"]["rows"]==128
        assert a["page_order_sha256"]==b["page_order_sha256"],(n,r,"different allocation")
        assert len(a["logits"]["full_logits_sha256"])==64
        assert a==b,(n,r,"logit mismatch")
    return len(plan)*128


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("stage","compare"))
    p.add_argument("first",type=Path)
    p.add_argument("second")
    args=p.parse_args()
    if args.action=="stage":
        stage(args.first,args.second)
    else:
        print("rows",compare(json.loads(args.first.read_bytes()),json.loads(Path(args.second).read_bytes())))
