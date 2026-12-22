"""Install an exact, single-request prefill V writer in the private engine only."""
import json
from pathlib import Path
import shutil

HERE = Path(__file__).resolve().parent


BLOCK = '''
def write_v(key, value, state, rows):
    global V_FUSED
    from c8_prefill_source import write_prefill
    if MODE not in ("guard", "shadow"):
        write_prefill((key,value),state.scales,state.packed,rows,write_key=False)
        return
    if V_FUSED is None:
        import value_runtime
        V_FUSED=value_runtime.load(CFG["value_writer"]["variant"])
    cache=state.packed[1]
    scale=state.scales[1]
    assert rows==64 and value.shape[0]==32768
    if MODE=="shadow":
        # Check both the results and the untouched first Decode page.
        assert scale.isfinite().all().item() and (scale>0).all().item()
        write_prefill((key,value),state.scales,state.packed,rows,write_key=False)
        other=torch.full_like(cache,-128)
        V_FUSED(value,scale,other)
        assert torch.equal(other[:64],cache[:64]), state.layer.layer_name
        assert bool((other[64]==-128).all())
    else:
        assert 48==len(V_VERIFIED)
        V_FUSED(value,scale,cache)
    V_CALLS.append(state.layer.layer_name)
    if MODE=="shadow":
        V_VERIFIED.add(state.layer.layer_name)

V_FUSED=None
V_CALLS=[]
V_VERIFIED=set()
'''


def evidence(m, pilot, variant, board):
    proof=json.loads(pilot.read_bytes())
    assert proof["completed"] and proof["board"]==board
    assert proof["digest"]==m.digest(HERE/"value_runtime.py")
    assert [row["case"] for row in proof["checks"]]==["random","ratio","ties","random2"]
    assert variant!="old" and all(z["bad"][variant]==z["bad"]["old"]==0 for z in proof["checks"])
    src=pilot.parent/"input"
    assert m.digest(src/"write_values.cce")==m.digest(HERE/"write_values.cce")
    assert m.digest(src/"write_values.o")==proof["binary"]
    return dict(digest=proof["digest"], source=m.digest(HERE/"write_values.cce"),
                binary=proof["binary"], proof=m.digest(pilot), variant=variant)


def install(m,stage,bench,cfg,study):
    assert study.kv=="static" and not study.decode_writer
    path,name=study.value_writer
    pilot=Path(path).resolve(strict=True)
    cfg["value_writer"]=evidence(m,pilot,name,study.board)
    shutil.copyfile(pilot.parent/"input"/"write_values.o",stage/"write_values.o")
    shutil.copyfile(HERE/"value_runtime.py",stage/"value_runtime.py")
    assert m.digest(stage/"c8_prefill_source.py")=="5a21a9fd66452becd0660914908aa77b2fff6dd01e73684dccad508595b53adf"
    probe=stage/"live_probe.py"
    overlay=stage/"c8_vllm_overlay.py"
    assert m.digest(overlay)=="bf916d0ac735159cd7b7eea72611a06d5bd68f2dd753e945f69e99fde459b34b"
    m.replace_once(overlay,"                    write_prefill((key, value), state.scales, state.packed, self.pack_rows, write_key=False)",
            """                    import live_probe
                    live_probe.write_v(key,value,state,self.pack_rows)""")
    m.replace_once(probe,"    HITS.clear()","    HITS.clear()\n    V_CALLS.clear()")
    m.replace_once(probe,"    return ret","""    ret["v_layers"]=len(set(V_CALLS))
    ret["v_calls"]=len(V_CALLS)
    ret["v_checked"]=len(V_VERIFIED)
    return ret""")
    probe.write_text(probe.read_text()+BLOCK)
    k="            assert mode == s['mode']"
    m.replace_once(bench,k,k+'''
            assert s["v_calls"]==s["v_layers"]==(48 if mode in ("guard","shadow") else 0),s
            assert s["v_checked"]==48''')
    for p in (probe,overlay,bench):
        compile(p.read_text(),str(p),"exec")
