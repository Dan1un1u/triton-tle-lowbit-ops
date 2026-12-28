"""Independent paired *accuracy* control with equal physical page orders.

Do not pin, remap or overwrite pages. In this separate process, observe the
actual page table at all four chunk boundaries and on first decode. The
extra readbacks make this test unsuitable as a headline timing comparison.
"""
from hashlib import sha256
import json
from pathlib import Path
import sys


def begin(worker):
    assert not getattr(worker,"_pv_pages",None)
    [[group]]=worker.model_runner.attn_groups
    builder=group.get_metadata_builder(0)
    original=builder.build
    snapshots=[]
    def observe(*args,**kwargs):
        meta=original(*args,**kwargs)
        if meta.num_prefill_tokens==8192 or len(snapshots)==4:
            n=(int(meta.max_kv_len)+127)//128
            snapshots.append(meta.block_tables[0,:n].cpu().tolist())
        return meta
    worker._pv_pages=(builder,original,snapshots)
    builder.build=observe


def end(worker):
    builder,original,pages=worker._pv_pages
    builder.build=original
    worker._pv_pages=None
    assert list(map(len,pages))==[64,128,192,256,257]
    order=pages[-1]
    assert len(set(order))==257 and all(p==order[:len(p)] for p in pages)
    return sha256(json.dumps(order,separators=(",",":")).encode()).hexdigest()


def steps(group):
    """One invocation of the underlying allocator per row of the schedule."""
    assert group>=0
    # Within each quartet: two first-for-current and two first-for-off.
    # Every physical position sees both first-arm choices over two quartets.
    for sweep in ((0,1,1,0) if group<4 else (0,1)):
        for slot in range(4):
            base=int((slot+group)%4 in (1,2))
            yield slot,("off","current")[base^sweep]


def measure(doc,run,ask_cases,publish,path):
    from time import monotonic
    start=monotonic()
    doc["layout_audit"]=True
    doc["rows"]=[]
    doc["aa"]=[]
    recent=[]
    seen=set()
    prior=None
    assert doc["build"]["panel"]==384 and not doc["forced"]
    for tok,i,parent,item,identity,_,_ in ask_cases:
        if len(item[1])!=32768:
            continue
        assert i==len(seen) and parent==identity and identity not in seen
        seen.add(identity)
        recent.append((tok,item,identity))
        if len(recent)<4:
            continue
        group=i//4
        output=[[] for _ in range(4)]
        temporal=[]
        for pos,arm in steps(group):
            case=recent[pos]
            ids=case[1][1]
            assert len(ids)==32768 and isinstance(ids[0],int)
            row=run(arm,group*4+pos,ids,case)
            temporal.append([pos,arm])
            output[pos].append(row)
        order=[col[0]["pages"] for col in output]
        assert len(set(order))==4 and all(all(v["pages"]==col[0]["pages"] for v in col) for col in output)
        if prior is None:
            prior=order
        assert order==prior
        for col in output:
            assert set(r["name"] for r in col)=={"off","current"}
            doc["rows"].append(col[:2])
            if len(col)==4:
                assert col[0]["name"]==col[3]["name"] and col[1]["name"]==col[2]["name"]
                doc["aa"].append(col[2:])
        doc.setdefault("order",[]).append(temporal)
        recent=[]
        doc["elapsed"]=monotonic()-start
        publish(path,doc)
        print("PAGE_CHECK",len(doc["rows"]),len(doc["aa"]),round(doc["elapsed"],1),flush=True)
    assert not recent and len(doc["rows"])==len(seen)==384 and len(doc["aa"])==16
    doc["done"]=True
    publish(path,doc)


def patch(source):
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"prefix_study"))
    from stage_lengths import replace
    body=replace(source,'    assert len(excluded)==(96 if panel==384 else 0)',
                 '    assert panel==384 and natural and not excluded')
    body=replace(body,'    worker._arm_active=True',
                 '    worker._arm_active=True\n    import same_pages\n    same_pages.begin(worker)')
    body=replace(body,'    worker._arm_active=False\n    return dict(table=',
                 '    worker._arm_active=False\n    import same_pages\n    return dict(pages=same_pages.end(worker),table=')
    body=replace(body,'        assert got==dict(table=expected,calls=96),got',
                 '        page_id=got.pop("pages")\n        assert got==dict(table=expected,calls=96),got')
    body=replace(body,'        p.update(index=i,name=name,control=got)',
                 '        p.update(index=i,name=name,control=got,pages=page_id)')
    start=body.index('    start=time.monotonic()\n\n    def block')
    end=body.index('\n\ndef stage(work,label,path,panel):',start)
    body=body[:start]+'''    import same_pages
    rows=cases(Path("/cases"),args.tokenizer,panel,set(ref["keys"]))
    same_pages.measure(doc,run,rows,publish,args.output)
'''+body[end:]
    return body


def stage(trial,label,plans):
    import common_engine
    # Reuse the identical four-arm runtime. The input generator has already
    # staged the full 384-panel corpus. Do not import a prior response file.
    common_engine.stage(trial,label,plans,96)
    dst=trial/label
    driver=dst/"common_engine.py"
    meta=dst/"consumer_build.json"
    info=json.loads(meta.read_bytes())
    assert info["panel"]==96 and "parent" not in info
    assert json.loads((dst/"qa_refs.json").read_bytes())["panel"]==384
    observer=dst/"same_pages.py"
    assert not observer.is_symlink() and not observer.exists()
    assert not driver.is_symlink()
    body=patch(driver.read_text())
    compile(body,str(driver),"exec")
    driver.write_bytes(body.encode())
    observer.write_bytes(Path(__file__).read_bytes())
    info["panel"]=384
    for file in (observer,driver):
        info["files"][file.name]=sha256(file.read_bytes()).hexdigest()
    meta.write_bytes(json.dumps(info,separators=(",",":")).encode())


if __name__=="__main__":
    assert __debug__ and len(sys.argv)==4
    stage(Path(sys.argv[1]),sys.argv[2],Path(sys.argv[3]))
