"""Estimate the cost of restoring every 128 keys on a shared P grid.

For each grid the variant pair uses the same quantized values, the same
V range expansion and the same protected bands. A common P step can
severely harm accuracy. These variants are never benchmarked as models.
"""
import json
import re
from pathlib import Path

from pressure_bound import paired
from risk import SHARED_PROBE


def inspect(code):
    info = {}
    for symbol,meta in code["kernels"].items():
        f = list(map(int,re.findall(r"Li([0-9]+)E",symbol)))
        if len(f) != 10 or f[7:9] != [0,24535201]:
            continue
        assert f[-1] % 4096 == 0 and meta["wavefront_size"] == 64
        v = 1279+f[-1]//4096 if f[-1] else 1246
        assert v not in info
        hist = meta["inner"]["histogram"]
        assert hist["v_mmac_i32_16x16x32_i8"] == 128
        assert not hist.get("v_mmac_f32_16x16x16_f16",0)
        assert hist["s_barrier"] == 4 and hist["global_load_dwordx4"] == 16
        info[v] = dict(instructions=meta["inner"]["instructions"],vgpr=meta["vgpr_count"],
            private_bytes=meta["private_segment_fixed_size"],exchanges=hist.get("ds_bpermute_b32",0),
            pack=hist["v_perm_b32"],fma=hist["v_pk_fma_f32"],waits=hist["s_waitcnt"])
    assert set(info) == {1246,*SHARED_PROBE}
    for v,(_,integer) in SHARED_PROBE.items():
        assert info[v]["exchanges"] == 0
        if integer:
            assert info[v-1]["fma"]-info[v]["fma"] == 33
    return info


def study(op, code):
    assert op["verified"] and op["binary"] == code["binary"]
    assert set(op["args"]["variants"]) == {1119,1246,*SHARED_PROBE}
    results = {}
    for row in op["tests"]:
        t = row["time"]
        dt = row["dtype"]
        assert t["graph_replay_verified"] and t["graph_batch"] == 2
        assert row["keys"] == 32768 and row["layer"] == 47 and dt not in results
        curves = results[dt] = {}
        a = row["accuracy"]
        for v,(power,integer) in SHARED_PROBE.items():
            if not integer:
                continue
            restored,carried = a[str(v-1)],a[str(v)]
            for x in (restored,carried):
                assert x["same_l2"] < .01 and x["full_matches_ready"]
                assert x["gain_masks"] == a["1246"]["gain_masks"]
                assert x["shift_position"] == a["1246"]["shift_position"]
                assert x["rescued_waves"] == a["1246"]["rescued_waves"]
            curves[power] = dict(per_group=t["median_us"][f"pv{v-1}_full"],
                deferred=t["median_us"][f"pv{v}_full"],original=t["median_us"]["pv1246_full"],
                saved_restore_us=paired(t["samples_us"],(v-1,v)),
                saved_total_us=paired(t["samples_us"],(1246,v)),
                pv_l2=[x["pv_only_l2"] for x in (restored,carried)],
                pv_worst=max(carried["head_pv_l2"]),
                same_l2=[x["same_l2"] for x in (restored,carried)])
    assert set(results) == {"fp16","bf16"}
    return dict(isa=inspect(code),diagnostic=results)


if __name__ == "__main__":
    root = Path(__file__).parent/"next_evidence"/"b232"
    print(json.dumps(study(*(json.loads((root/n).read_bytes())
                            for n in ("both.json","linked.json"))),indent=2))
