import json
from pathlib import Path
import unittest

import achieved
from reduction_counters import packet, split, GRID, SIZES


def get(key):
    return json.loads((Path(__file__).with_name("evidence")/(key+".json")).read_bytes())


class Brackets(unittest.TestCase):
    def setUp(self):
        self.wave = get("m247d-op")
        self.op = get("m258op-op")

    def test_match_stock_and_clocks(self):
        all_sites = achieved.occupancy(self.op, self.wave)
        self.assertEqual(set(all_sites), set(GRID))
        self.assertEqual(sum(v["n"] for k in all_sites.values()
                             for v in k["diagnostic"].values()), 420)
        self.assertEqual(all_sites["encode"]["release_lds"], 20480)

    def test_unchanged_allocation_different_binary(self):
        self.op["binaries"]["p_duet"]["gate"]["sha256"] = "b"*64
        with self.assertRaises(AssertionError):
            achieved.occupancy(self.op,self.wave)

    def test_geometry(self):
        for role,sizes in SIZES.items():
            obj = self.wave["objects"][role]["stock"]
            for lds in sizes:
                threads = obj["waves"]*64
                cap = dict(groups=GRID[role],threads=threads,program=obj["sha256"],
                           lds=lds,blocks_per_cu=1,waves_per_cu=obj["waves"],symbol=obj["name"])
                r = dict(name=role+"_"+str(lds), symbol=obj["name"], grid=GRID[role], code=obj,
                         threads=threads, lds=lds, reported=dict(lds=((lds+511)//512)*512,
                         scr=0,arch_vgpr=((obj["vgprs"]+3)//4)*4))
                packet(r,cap,role,lds,obj)
                for field in ("lds","arch_vgpr","scr"):
                    broken = dict(r,reported={**r["reported"],field:r["reported"][field]+1})
                    with self.assertRaises(AssertionError):
                        packet(broken,cap,role,lds,obj)

    def test_odd_even_replay(self):
        s = [{"words":n}for n in [1,21,5,16,3,18]]
        v = split(s,"words")
        self.assertEqual((v["forward"],v["reverse"]),(3,18))
        with self.assertRaises(AssertionError):
            split(s[:-1],"words")
