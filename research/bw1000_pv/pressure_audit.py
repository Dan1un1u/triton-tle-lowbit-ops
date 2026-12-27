"""Controlled issue and address perturbations on terminal prefill (A130).

Reconstruct from linked code and retained samples. Count instructions, not
compiler IR operations. Timings are paired by round, with crossed order inside
a round. These are pressure responses, not additive times on the critical path.
"""
import json
import re
import statistics as st
from pathlib import Path


def analyze(op, code):
    assert code["binary"] == op["binary"] and op["verified"]
    test, = op["tests"]
    assert (test["keys"], test["layer"], test["dtype"]) == (32768, 47, "fp16")
    t = test["time"]
    assert t["graph_replay_verified"] and t["graph_batch"] == 2
    # Select the no-prefix template by schedule and encoded options. The same
    # pickup can occur with early and late prefetch of K.
    fast = 161 | (3 << 13) | (1 << 24)
    two = fast | (1 << 16)
    delayed = 943866578
    arms = {(675430482,161):1119, (675430482,fast):1153,
            (delayed,16842913):1175, (delayed,two):1176, (delayed,fast):1177}
    for m,i in [(1,1186),(2,1187),(3,1195),(4,1188),(6,1189),(7,1196)]:
        arms[delayed,two | m<<17] = i
    for m,i in [(1,1197),(2,1198),(4,1199),(6,1200)]:
        arms[delayed,fast | m<<17] = i
    assert set(arms.values()) == set(op["args"]["variants"])
    by_arm = {}
    for symbol, rec in code["kernels"].items():
        tune,_,lead,pickup = map(int, re.findall(r"Li([0-9]+)E",symbol)[5:9])
        if lead:
            continue
        arm = arms.pop((tune,pickup))
        h = rec["inner"]["histogram"]
        assert rec["private_segment_fixed_size"] == rec["vgpr_spill_count"] == 0
        assert rec["wavefront_size"] == 64
        extra_load = arm in (1186,1187,1189,1195,1196,1197,1198,1200)
        extra_lanes = arm in (1188,1189,1196,1199,1200)
        extra_lds = arm in (1195,1196,1175)
        assert h["v_mmac_i32_16x16x32_i8"] == (64 if arm==1175 else 128+64*extra_lanes)
        assert h.get("v_mmac_f32_16x16x16_f16",0) == 128*(arm==1175)
        assert h["s_barrier"] == (4 if arm in (1119,1153,1177,1197,1198,1199,1200) else 6)
        assert h["global_load_dwordx4"] == 16+4*(extra_load or arm==1175)
        assert h["ds_read_b128"] == 16+16*extra_lds
        assert h["ds_write_b128"] == 8+4*extra_lds
        a = test["accuracy"][str(arm)]
        ctrl = test["accuracy"]["1153"]
        assert a["same_l2"] < .01 and a["full_matches_ready"]
        if arm != 1175:
            for key in ("rescued_waves","pv_only_l2","head_same_l2","same_l2","actual_l2"):
                assert a[key] == ctrl[key], (arm,key)
        by_arm[str(arm)] = dict(vgpr=rec["vgpr_count"],instructions=rec["inner"]["instructions"],
                               full_ms=t["median_us"][f"pv{arm}_full"]/1000)
    assert not arms
    def contrast(*terms):
        # First arm minus second, optionally minus a second difference.
        obs = [t["samples_us"][f"pv{i}_full"] for i in terms]
        assert len(terms) in (2,4) and all(len(v)==25 for v in obs)
        delta = sorted(sum(q*r for q,r in zip((1,-1,-1,1),row))/1000
                       for row in zip(*obs,strict=True))
        # With 25
        # independent continuous pairs, ranks 8 and 18 cover the median
        # at least 95% by a binomial sign test. Keep raw rounds for drift.
        return dict(arms=list(terms), median_ms=st.median(delta), sign_interval_ms=[delta[7],delta[-8]],
                    positive=sum(d>0 for d in delta))
    return dict(arms=by_arm,
                measured={k:contrast(*seq) for k,seq in dict(
                    float_joint=(1175,1176), same_address=(1186,1176), other_address=(1187,1176),
                    address_effect=(1187,1186), mmac=(1188,1176), lds_after_load=(1195,1187),
                    duplicate_path=(1195,1176), combined=(1196,1176), remaining=(1175,1196),
                    issue_interaction=(1189,1187,1188,1176), total_interaction=(1196,1195,1188,1176),
                    one_panel_same=(1197,1177), one_panel_other=(1198,1177),
                    one_panel_mmac=(1199,1177), one_panel_both=(1200,1177)).items()})


if __name__ == "__main__":
    root = Path(__file__).parent / "next_evidence" / "a130"
    print(json.dumps(analyze(*(json.loads((root / name).read_bytes())
                              for name in ("tail.json", "linked.json"))),indent=2))
