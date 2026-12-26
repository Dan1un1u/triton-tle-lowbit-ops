"""Unscored synthetic calibration and held-out workload stress tests only.

Do not reference any 384-item evaluation text, answer, or benchmark sample.
Each generated prompt is exactly 32K tokens, saved in hash form only.
"""
import json
from pathlib import Path
from random import Random
from p800_portable_progress import publish, token_hash

KINDS=("memo", "program", "stream", "repeat")


def make(tokenizer,index):
    rng=Random(470812+index)
    columns=("region","count","volume","timestamp","batch","site","event","delta")
    names=("Mango","Fern","Stone","Green","River","Amber","Oak","Lake",
           "Pine","Creek","South","Museum","Castle","North","Park","City")
    verbs=("tracked", "reported", "observed", "entered", "updated", "reviewed", "predicted")
    blocks=[]
    kind=KINDS[index]
    prefix=tokenizer.encode("Read the following records.\n",add_special_tokens=False)
    ending=tokenizer.encode("\nHow many records mention the Oak region? Please explain.",add_special_tokens=False)
    while len(blocks)<2200:
        key=rng.choice(names)
        value=rng.randint(120,790156)
        column=rng.choice(columns)
        event=f"{key} {rng.choice(names)} {rng.choice(verbs)} a {column} of {value} in {rng.choice(names)}."
        if kind=="program":
            event=(f"def process_{len(blocks)}(row):\n    if row.get('area') == '{key}':\n"
                   f"        return row['{column}'] * {value}\n    return None\n")
        elif kind=="stream":
            event=json.dumps({column:value, "id":len(blocks), "site":key, "data":rng.sample(names,5)})
        elif kind=="repeat":
            event="The field team recorded a Stone region forecast. A new record was entered on a Friday."
        blocks.append(event)
    body=tokenizer.encode("\n".join(blocks),add_special_tokens=False)
    ids=prefix+body[:32768-len(prefix)-len(ending)]+ending
    assert len(ids)==32768
    return ids


def run(engine,args,rpc,report,ask,kinds,layers):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(str(args.tokenizer),local_files_only=True)
    root=Path("/probe")
    assert len(kinds)==len(set(kinds)) and set(kinds)<=set(KINDS)
    assert sorted(set(layers))==layers and 0<=min(layers)<=max(layers)<192
    assert not (root/"live-tensors").exists()
    report["synthetic_diagnostics"]=[]
    for name in kinds:
        dst=root/("calibrate-"+name)
        assert not dst.exists()
        ids=make(tok,KINDS.index(name))
        assert rpc(engine,"set_p800_compact_contexts",(8192,16384,24576,32768),layers)==[0]
        row=ask(ids,0)
        assert row["projection_arm"]=="candidate"
        assert len(row["natural_token_ids"])==128 and row["audit"]["graph_replays"]==127
        assert row["long_mixed_launches"]=={24576:96,32768:96}
        src=root/"live-tensors"
        assert {f.name for f in src.glob("*.pt")}=={f"tail-layer-{i}.pt" for i in layers}
        src.rename(dst)
        report["synthetic_diagnostics"].append(dict(name=name,digest=token_hash(ids),layers=layers,
            history=row["long_history_sha256"],dispatch=row.get("pv_dispatch"),graph_replays=127))
        print("PV_CALIBRATE",name,len(layers),flush=True)
        publish(args.output,report)
    report["completed"]=True
    publish(args.output,report)
