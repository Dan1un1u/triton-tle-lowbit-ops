"""Offline guards binding each Decode shortcut to its real-graph shadow and binary."""
import re

KEYS={"hidden":"hidden_qkv","router":"norm_router","tail":"wave_tail"}
TAIL_MODE=31


def bound(audit, proof, *, bus, binary, plan, expected=None):
    """Verify exactly the observed set. A missing observer may not silently pass."""
    choices={key for key,name in KEYS.items() if name in audit}
    assert choices=={key for key,name in KEYS.items() if name in proof}
    if expected is not None:
        assert choices==set(expected)
    if not choices:
        return {}
    assert proof["verified"] and proof["steps"]==6096 and proof["replays"]==127
    assert proof["bus"]==bus and proof["attention"]==binary
    live={}
    for choice in sorted(choices):
        name=KEYS[choice]
        stamp=live[name]=audit[name]
        s=proof[name]
        assert not stamp["shadow"]
        if choice=="hidden":
            assert s["rows"]==47*127 and s["layers"]==list(range(1,48))
            assert s["mode"]==[16,True,256] and s["verified"] and s["shadow"]
            assert s["changes"]==[0]*6 and s["different_rows"]==0
            assert s["different_by_layer"]==[0]*47
            assert re.fullmatch("[0-9a-f]{64}",s["compiled"]["hash"])
            fields=("mode","compiled","layers")
        elif choice=="router":
            assert s["rows"]==6096 and s["checked"] and s["layers"]==list(range(48))
            assert s["rank_order"]==s["membership"]==s["weight_changes"]==s["selected_logit_changes"]==0
            assert s["changed_outputs"]==[0]*4 and 0<=s["max_row_l2"]<.01
            assert s["bus"]==bus and s["sites"]==plan and s["attention"]==binary
            fields=("binary","layers")
        else:
            assert s["verified"] and s["shadow"] and s["calls"]==48 and s["rows"]==6096
            assert s["mode"] in range(24,32) and s["tree"]==2 and s["changes"]==[0]*6
            assert s["rows_by_layer"]==[[0]*3]*48
            assert s["l2"]==s["worst_l2"]==[0.]*3
            assert re.fullmatch("[0-9a-f]{64}",s["library"])
            fields=("mode","tree","calls","library")
        assert all(s[k]==stamp[k] for k in fields)
    return live


def tail_checked(tests,isa,proof):
    """Do not mix probe and timed binaries, even with the same entry-point name."""
    q=proof["wave_tail"]
    assert tests["library"]==isa["binary"]==q["library"]
    assert tests["complete"] and tests["tree"]==q["tree"]==2
    assert tests["probe"]["changed"][2]==0 and tests["probe"]["rounds"]==128
    assert tests["layers"]==[0,12,24,47] and tests["timing"]["graph_replay_verified"]
    k=str(q["mode"])
    rows=tests["tests"][k]
    assert len(rows)==4
    for row in rows:
        assert row["changed"]==[0]*3 and row["timed"]==0
        assert all(0<=x<.01 for x in (*row["l2"],row["timed_l2"]))
    if k!="24":
        stress=tests["math_stress"][k]
        assert stress["rows"]==8192 and str(stress["mode"])==k
        assert stress["changed"]==[0]*4 and stress["worst_l2"]==[0.]*3
    if k=="31":
        assert tests["activation"]["elements"]==4391168
        assert tests["activation"]["results"]["7"]["count"]==0
