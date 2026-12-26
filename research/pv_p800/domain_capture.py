"""Unscored synthetic calibration and held-out workload stress tests only.

Do not reference any 384-item evaluation text, answer, or benchmark sample.
Each generated prompt is exactly 32K tokens, saved in hash form only.
"""
import json
from pathlib import Path
from random import Random
from p800_portable_progress import publish, token_hash

KINDS=("memo", "program", "stream", "repeat", "logbook", "tables", "columns", "bilingual", "dialogue",
       "citations", "catalog", "nested")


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
    if kind=="logbook":
        prefix=tokenizer.encode("请阅读以下观察日志，比较不同站点。\n",add_special_tokens=False)
        ending=tokenizer.encode("\n请给出两种值得进一步复核的天气变化。",add_special_tokens=False)
    if kind=="tables":
        prefix=tokenizer.encode("Join the daily and weekly reports below.\n",add_special_tokens=False)
        ending=tokenizer.encode("\nWhich sources had the greatest spread?",add_special_tokens=False)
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
        elif kind=="logbook":
            phase=len(blocks)//122
            item=rng.choice(("阵雨转晴","清晨有雾","风向改变","午后短时降温","东侧有云"))
            event=(f"【第{phase+1}期】{key} 站，{len(blocks)%31+1} 日，编号 {value}。"
                   f"本次记录为{item}，相邻站 {rng.choice(names)} 读数变化 {value%19-8}。")
        elif kind=="tables":
            if len(blocks)%177<88:
                event=f"{key},{value:08d},{value/790156:.8f},{rng.getrandbits(64):016x}"
            else:
                event="| Weekly summary | oak | unavailable | 0 | no updates |"
        elif kind=="columns":
            # Alternating missing-data and hex/digit runs of a different period.
            if len(blocks)%83<27:
                event=("Missing | -- | 0.000 | 0.000 | 0.000 | note unavailable | ")*2
            else:
                event="{} {:010d} {:016x} {:.13f} {:07d}".format(
                    rng.choice(names),value,rng.getrandbits(64),rng.random(),rng.randrange(9999999))
        elif kind=="bilingual":
            if len(blocks)%241<102:
                event=(f"书页 {len(blocks)+1}，站点 {key} 今日新增订单 {value%516} 件，"
                       f"已处理 {value%147} 件。其余状态待核对。")
            else:
                event=(f"Revision {value%47}, {key} assigned to {rng.choice(names)}. "
                       f"The receipt covers items missing from ticket {value}.")
        elif kind=="dialogue":
            if not len(blocks)%2:
                event=f"Analyst: Is the {column} for site {key} different from yesterday's report?"
            else:
                event=(f"Operator: The prior entry was {value}. "
                       f"The team should still verify the {rng.choice(columns)}.")
        elif kind=="citations":
            parts=rng.sample(names,3)
            event=(f"[{len(blocks)+1}] {parts[0]} R., {parts[1]} P., {parts[2]} C. "
                   f"{key} station {column} simulated. No. {value}, "
                   f"pp. {value%33}-{value%33+14} ({1950+value%75}).")
        elif kind=="catalog":
            if len(blocks)%29==0:
                event=f"### {key} collection #{value}. Notes and revisions follow."
            elif len(blocks)%29==1:
                event="| ID | Original | Delivery information | Rate | Available |"
            else:
                event=f"| {value} | {key} | {rng.choice(names)} / {column} | {value%229:03d} | {'Y' if value%3 else 'N'} |"
        elif kind=="nested":
            event=(f'<reading id="{len(blocks)}"><site>{key}</site>'
                   f'<{column} code="{value}">{value%47-23}</{column}></reading>')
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
