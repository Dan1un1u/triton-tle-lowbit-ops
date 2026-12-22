"""Local structural tests. No inference, NPU, model or task assets required."""
from pathlib import Path
import sys
from collections import Counter
import unittest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))

from campaign import parts, SETS  # noqa: E402
import score  # noqa: E402
import layer_plan  # noqa: E402
import timing  # noqa: E402
import device_report  # noqa: E402


def plan():
    return dict(float_mid=False, float_layers=[0,1,*range(42,48)],sha="p",mid_sha="m",
                inner_sha="f",inner_mid_sha="t",
                fusion_policy=dict(extra_fp=[],keep_orbit=[],series={},
                                   buffers={"control":"stock","control16":"stock",
                                            "pv":"stock","pv16":"stock"}))


def trial(key,cfg):
    hits=[(layer,c,layer_plan.proof(cfg,key,layer,c)) for layer in range(48) for c in layer_plan.LENGTHS]
    return dict(output_token_sha256="yes",decode_graph_replays=127,
                pv_workers=[dict(rank=i,mode=key,hits=list(hits)) for i in range(2)],
                attention_dispatch=[dict(rank=i,expanded_layers=0,context_calls={str(c):48 for c in layer_plan.LENGTHS})
                                   for i in range(2)])


class Dispatch(unittest.TestCase):
    def test_route(self):
        cfg=plan()
        self.assertEqual(timing.proof(trial("guard",cfg),cfg,"guard","yes"),
                        {"pv":80,"pv16":40,"control":16,"control16":8})
        self.assertEqual(timing.proof(trial("inner16",cfg),cfg,"inner16","yes"),
                         {"control":96,"control16":48})
        cfg["float_mid"]=True
        self.assertEqual(timing.proof(trial("guard",cfg),cfg,"guard","yes"),
                         {"pv":80,"control":16,"control16":48})

    def test_unchanged_control(self):
        cfg=plan()
        p=cfg["fusion_policy"]
        p["buffers"]["mix"]="vfast"
        p["series"]={str(c):dict(binary="mix",sha="x") for c in layer_plan.LENGTHS[1:]}
        p["extra_fp"]=[4]
        p["keep_orbit"]=[5]
        self.assertEqual(layer_plan.proof(cfg,"guard",3,24576),"x")
        self.assertEqual(layer_plan.proof(cfg,"guard",4,24576),"f")
        self.assertEqual(layer_plan.proof(cfg,"shadow",5,24576),"p")
        self.assertEqual(layer_plan.proof(cfg,"orbit8",4,24576),"p")
        self.assertEqual(layer_plan.proof(cfg,"guard",47,32768),"f")
        self.assertEqual(layer_plan.preparation(cfg,"mix",3,24576,"guard"),("vfast",True))
        self.assertEqual(layer_plan.preparation(cfg,"mix",3,32768,"guard"),("vfast",False))

    def test_rank_swap_or_stale_object_is_detected(self):
        cfg=plan()
        for change in ("hash","rank","token","count","replays"):
            z=trial("guard",cfg)
            if change=="hash":
                z["pv_workers"][1]["hits"][-1]=(47,32768,"p")
            elif change=="rank":
                z["pv_workers"][1]["rank"]=0
            elif change=="token":
                z["output_token_sha256"]="no"
            elif change=="count":
                z["attention_dispatch"][0]["context_calls"]["16384"]=47
            else:
                z["decode_graph_replays"]=126
            with self.assertRaises(AssertionError):
                timing.proof(z,cfg,"guard","yes")


class Assessment(unittest.TestCase):
    def test_heldout(self):
        totals=Counter()
        slots=set()
        for name,_,rows in parts():
            k=0
            for part in rows:
                op,num,start,count=part.split(":")
                self.assertEqual(int(start),0)
                self.assertNotIn((op,num),slots)
                slots.add((op,num))
                k+=int(count)
            self.assertLessEqual(k,216)
            totals[name]+=k
        self.assertEqual(totals,{n:sum(s[2]) for n,s in SETS.items()})
        self.assertEqual(sum(totals.values()),1627)
        self.assertEqual(len(list(parts())),9)

    def test_field_positions(self):
        row=dict(field_mask=[1]*6+[0,0],numbers=8,correct=False,recovered=8)
        self.assertEqual(score.score(row,"records"),{"correct":0,"fields":.75})
        row["correct"]=True
        with self.assertRaises(AssertionError):
            score.score(row,"records")

    def test_paired(self):
        self.assertEqual(score.paired([0,1],[1,0])["pp"],0)
        self.assertEqual(score.paired([0,0],[1,1])["interval"],[100.,100.])
        self.assertEqual(timing.compare([[2,1,3]],[[1,1,2]])["paired_saved_ms"],[1,0,1])
        with self.assertRaises(AssertionError):
            score.paired([1]*3,[1]*2)
        with self.assertRaises(AssertionError):
            timing.compare([],[])

    def test_profiles_are_disjoint(self):
        rows=[]
        for i in range(48):
            rows.append((10*i,6.,"FusedInferAttentionScore","46"))
            rows.append((10*i,8.,"flagos_swiglu_band_32_0","36"))
        for i in range(97):
            rows.append((i*2,1.,"AivKernel","46"))
            rows.append((i*2,1.,"hcom_allReduce","N/A"))
            rows.append((i*3,2.,"allreduceAicpuKernel","11"))
        rows.append((490,2.,"hcom_allGather","N/A"))
        result=device_report.breakdown(sorted(rows),False)
        self.assertEqual(sum(result["disjoint_us"].values()),492.)
        self.assertEqual(result["by_op_us"]["SwiGLU"],384.)
        # Of 96 visible us, 19 are covered by TP on the critical stream.
        self.assertEqual(result["disjoint_us"]["SwiGLU"],96.-19.)


if __name__=="__main__":
    unittest.main()
