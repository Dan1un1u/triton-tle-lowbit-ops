"""Train interval choices after adding two failing prompt families as calibration.

The old tables/logbook results remain held-out for plans 16..23 only. Plans
25..28 use those as part of the fit. They never read the scored benchmark,
nor the three subsequent columns, bilingual and dialogue prompts.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import json

from materialize_windows import pack, TARGET
from window_fit import ALL, load, fit, score


TRAIN=ALL+("tables","logbook")
ROUTES={
    25:(.005,.008,False),
    26:(.004,.006,False),
    27:(.006,.009,False),
    28:(.005,.008,True),
}


def write_report(root,report,update,cv=True):
    blocks,digests=load(root,TRAIN)
    info=dict(calibration=TRAIN,sources=digests,next_holdout=["columns","bilingual","dialogue"],policies={})
    code=['"""K640 interval choices from seven calibration traces (research/pv_p800/stress_fit.py)."""',
          'ADDITIONAL={']
    for key,(limit,cap,prefix) in ROUTES.items():
        def train(group):
            return fit(blocks,group,False,prefix,limit,cap,TRAIN)
        table=train(TRAIN)
        stats=score(blocks,table,TRAIN)
        entry=info["policies"][key]=dict(layer_limit=limit,kv_limit=cap,front_only=prefix,
                                        fit=stats,leave_one_out={})
        if cv:
            for hold in TRAIN:
                other=train(tuple(k for k in TRAIN if k!=hold))
                scores=score(blocks,other,TRAIN)
                entry["leave_one_out"][hold]={k:r[hold] for k,r in scores.items()}
        code.append(f"    {key}: (")
        for pair in zip(table[:48],table[48:]):
            code.append("        "+str(pack(pair))+",")
        code.append("    ),")
        print(key,"average panels",*(round(row["mean_caps"],3) for row in stats.values()),
              "held-out violations",sum(len(r["over1"]) for fold in entry["leave_one_out"].values() for r in fold.values()),flush=True)
    code.append("}")
    data=("\n".join(code)+"\n").encode()
    dest=TARGET.with_name("pv_robust.py")
    if update:
        dest.write_bytes(data)
    assert dest.read_bytes()==data
    info["table_sha256"]=sha256(data).hexdigest()
    report.write_bytes((json.dumps(info,indent=2,allow_nan=False)+"\n").encode())


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("report",type=Path)
    p.add_argument("--write",action="store_true")
    p.add_argument("--skip-cv",action="store_true")
    a=p.parse_args()
    write_report(a.root,a.report,a.write,not a.skip_cv)
