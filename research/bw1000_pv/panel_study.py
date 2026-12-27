"""Isolate Prefill Gate lowering and Attention policy in one loaded engine.

The 1119 arms here share the NEW Decode graph, projections and expert
layout. Use a separate unmodified 1119 arm for the real total gain.
"""
from pathlib import Path
import hashlib
import json
import math
import statistics

from panel_contract import storage
import prefill_rules
from site_study import decode
from system_study import sequence, select, hit_proof, KEYS
from schedule_audit import TIMES, TRAJECTORY, ci


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# The only numerical changes in the site arms are substitutions for
# the main-path kernel. Leave every other (layer, length) untouched.
LADDER = (1175,1176,1230,1231,1232,1233,1234,1235,1229)


ISSUE = (1229,1238,1245,1246,1247,1248)


def hot_versions(policy,v):
    control="1246" if policy["counts"].get("1246") else "1229"
    if not policy["counts"].get(control) or v not in (ISSUE if control=="1246" else LADDER):
        raise ValueError("PV controls need the carried main path")
    versions=[]
    for item in policy["specs"]:
        version,rest=item.split("/",1)
        versions.append(f"{v}/{rest}" if version==control else item)
    return prefill_rules.plan(versions)[0]


def design(gate,policy,op,expert,matched=False):
    assert storage(gate)=="p16n" and gate!="p16n"
    assert expert["kernels"][gate]["sha256"]!=expert["kernels"]["p16n"]["sha256"]
    prefill_rules.validated(policy,op)
    arms=[]
    settings=(("p16n","1119"),("p16n","policy"),(gate,"1119"),
              (gate,"policy"),(gate,"1153"),(gate,"1175"),(gate,"1176"))
    if matched:
        settings=[(gate,v) for v in ("1119","1232","1233",*[f"sites-{v}" for v in LADDER])]
    if policy["counts"].get("1246"):
        assert not matched
        settings=[(gate,v) for v in ("1119",*[f"sites-{v}" for v in ISSUE])]
    for name,version in settings:
        if version.startswith("sites-"):
            variant=1153
            refine=hot_versions(policy,int(version.split("-")[1]))
            prefill_rules.validated(refine,op)
        elif version!="policy":
            variant,refine=decode(version,op)
        else:
            variant,refine=1153,policy
        arms.append(dict(flow=f"{variant}/256/{name}",gate=name,variant=variant,
                         policy=version,refinement=refine))
    return arms


def analyze(data,op,moe):
    assert __debug__ and data["complete"] and data["graph_mode"]=="FULL_DECODE_ONLY"
    assert data["shape"]==[32768,8192,128] and data["fixed"]==TRAJECTORY
    assert data["binary"]==op["binary"] and data["stage"]==op["stage"]
    proof=data["expert"]
    for k in ("p16n",data["gate"]):
        for trial in moe["tests"]:
            assert trial["kernels"][k]==proof["kernels"][k]
            assert trial["mix256"]==proof["mix256"]
            for name in (k,k+"_mix"):
                assert moe["correct"][name]
                row=trial["with_mix"]["check"][name]
                assert row["codes_and_scales_exact"] and row["down_exact"] and row["out_exact"]
                assert 0<=row["out_l2"]<.01
    matched=data.get("matched",False)
    arms=design(data["gate"],data["policy"],op,proof,matched)
    assert data["arms"]==arms
    expected=list(range(len(arms)))
    rounds=data["rounds"]
    assert rounds>=14 and rounds%(2*len(arms))==0
    assert len(data["samples"])==rounds*len(arms)
    seen=[[] for _ in arms]
    for ix,row in enumerate(data["samples"]):
        r,j=divmod(ix,len(arms))
        i=sequence(expected,r)[j]
        assert (r,i)==(row["round"],row["arm"])
        arm=arms[i]
        assert all(math.isfinite(row[k]) and 0<row[k]<=row["wall_s"] for k in TIMES)
        assert row["hash"]==TRAJECTORY
        a=row["audit"]
        assert a["frozen_output_steps"]==128 and a["graph_replays"]==127
        assert [x for x in a["scheduled_items"] if x]==[8192]*4+[1]*127
        assert a["producer"]["captured"]==48 and a["producer"]["calls"]==192
        assert a["producer"]["binary"]==data["projection"] and not a["producer"]["checked"]
        assert a["decode_route"]["binary"]==data["route"] and a["decode_route"]["captured"]==48
        assert a["decode_route"]["mode"]=="key"
        for key in ("decode_pages","decode_mv"):
            assert a[key]==data[key] and not a[key]["shadow"]
        assert a["decode_mv"]["modes"]=={"gate":53}
        assert a["decode_pages"]["captured"]==48 and a["decode_pages"]["choice"]=="serial"
        hit_proof(a,arm["flow"],proof)
        pv=a["pv"]
        assert pv["variant"]==arm["variant"] and pv["calls"]==192 and pv["fit_layers"]==48
        assert pv["by_keys"]==a["attention_kv_lengths"]==dict.fromkeys(map(str,KEYS),48)
        assert pv.get("refinement")==arm["refinement"]
        if arm["refinement"]:
            assert pv["effective"]==arm["refinement"]["counts"]
        else:
            assert not pv.get("effective") or pv["effective"]=={str(arm["variant"]):192}
        seen[i].append(row)
    def contrast(a,b,other=None):
        res={}
        for key in TIMES:
            values=[1e3*(x[key]-y[key]) for x,y in zip(seen[a],seen[b],strict=True)]
            if other:
                u,v=other
                values=[z-1e3*(x[key]-y[key]) for z,x,y in zip(values,seen[u],seen[v],strict=True)]
            res[key]=dict(saved_ms=statistics.median(values),ci95_ms=ci(values),wins=sum(t>0 for t in values))
        return res
    if matched:
        # 0:1119 1:all-FP 2:all-P127. 3..11 follow LADDER.
        tests=((0,11),(1,2),(1,11),(3,4),(3,5),(4,6),(5,6),(5,7),(6,8),
               (7,8),(8,9),(8,10),(9,11),(10,11),(7,11),(2,8),(1,7))
        pairs={f"{i}-{j}":contrast(i,j) for i,j in tests}
        pairs["exp_x_pv"]=contrast(5,6,(3,4))
        pairs["carry_x_pv"]=contrast(7,8,(5,6))
        pairs["schedule_x_gain"]=contrast(9,11,(8,10))
    elif data["policy"]["counts"].get("1246"):
        # 1: early K, all P. 2: early K, deferred P. 3/4: late K.
        pairs={f"{i}-{j}":contrast(i,j) for i,j in
               ((0,4),(1,2),(1,3),(1,4),(2,4),(3,4),(5,4),(6,4))}
        pairs["delay_x_packing"]=contrast(3,4,(1,2))
    else:
        pairs={f"{i}-{j}":contrast(i,j) for i,j in
               ((0,2),(1,3),(0,1),(2,3),(0,3),(2,4),(4,3),(5,6),(6,4),(5,3))}
        pairs["interaction"]=contrast(1,3,(0,2))
    return dict(median_ms=[{k:statistics.median(x[k]*1e3 for x in arm) for k in TIMES} for arm in seen],
                rescues=[sum(x["audit"]["pv"]["rescue_waves"] for x in arm) for arm in seen],pairs=pairs)


def run(engine,report,op,args):
    from pv_common import inputs,rpc,sampler
    from bw1000_official_aiter_graph import publish,sample_request
    assert not any((args.natural,args.site_arms,args.timeline,args.mv_shadow,args.page_shadow,
                    args.snapshot_layers,args.system_arms,args.refine_v))
    assert args.solo and args.producer=="both" and args.decode_route=="key"
    assert args.decode_pages=="serial" and args.mv_gate==53 and args.mv_o is None
    gate=args.dataflow.split("/")[-1]
    plan=report["refinement"]
    expert=report["expert_proof"]
    arms=design(gate,plan,op,expert,args.pv_cross)
    assert args.rounds>=14 and args.rounds%(2*len(arms))==0
    prompt,_=inputs()
    params=sampler()
    path=Path("panel-cross.json")
    abi=report["capture"]["projection_capture"]
    data=dict(matched=args.pv_cross,board=report["dispatch"]["pci_bus_id"],gate=gate,policy=plan,expert=expert,
              route=report["route"]["binary"],stage=report["stage"],binary=report["binary"],
              projection=report["producer_check"]["binary"],producer=report["producer_check"]["sha256"],
              shape=[len(prompt),report["chunk"],128],graph_mode=report["graph_mode"],
              fixed=TRAJECTORY,decode_mv=abi,arms=arms,rounds=args.rounds,samples=[],complete=False,
              proof=digest("proof.json"),pages=digest("page-checked.json"),mv=digest("mv-checked.json"))
    assert not rpc(engine,"select_pv",False)
    for r in range(-2,args.rounds):
        for i in sequence(list(range(len(arms))),r):
            arm=arms[i]
            identity=rpc(engine,"arm_pv",arm["variant"],list(KEYS),256)
            assert identity["binary"]==data["binary"] and identity["stage"]==data["stage"]
            assert identity["coverage"]==report["coverage"] and identity["variant"]==arm["variant"]
            if arm["refinement"]:
                selected=arm["refinement"]
                assert rpc(engine,"configure_sites",selected)==prefill_rules.plan(selected["specs"])[1]
            select(engine,arm["flow"],expert)
            assert rpc(engine,"select_pv",True)
            y=sample_request(engine,prompt,params,r)
            assert not rpc(engine,"select_pv",False)
            assert y["output_token_sha256"]==TRAJECTORY
            h=y["audit"]
            assert h["graph_replays"]==127 and h["decode_mv"]==abi
            assert data.setdefault("decode_pages",h["decode_pages"])==h["decode_pages"]
            hit_proof(h,arm["flow"],expert)
            assert h["pv"].get("refinement")==arm["refinement"]
            if r>=0:
                data["samples"].append(dict(round=r,arm=i,hash=y["output_token_sha256"],
                               audit=h,**{k:y[k] for k in TIMES}))
            print("panel",r,i,round(y["prefill_s"],6),round(y["wall_s"],6),flush=True)
        if r>=0:
            publish(path,data)
    data["complete"]=True
    data["summary"]=analyze(json.loads(json.dumps(data)),op,json.loads(Path("moe-proof.json").read_bytes()))
    publish(path,data)
