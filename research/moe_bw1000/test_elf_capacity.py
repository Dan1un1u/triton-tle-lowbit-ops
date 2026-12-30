"""Test the occupancy join without a GPU or fabricated benchmark timings."""
from copy import deepcopy
from pathlib import Path
import json
import unittest

from flow import bind_hip,ceiling


class TestCaps(unittest.TestCase):
    def setUp(self):
        evidence=Path(__file__).resolve().parent/"evidence"
        def data(s):return json.loads((evidence/("m183r"+s+".json")).read_bytes())
        self.op=data("-dpmc")["projection"]
        self.elf=data("co-elf")
        for part,name,id,block,grid in (("productgate","ffn_product","13",128,768),
                                        ("producttail","ffn_tail","164",512,128)):
            blob=self.elf["binary"][name]
            item=blob["entries"][id]
            # Dummy driver maximum for interface tests only.
            raw=dict(program=blob["device_elf"],symbol=item["symbol"],groups=grid,
                     threads=block,lds=0,blocks_per_cu=1,waves_per_cu=block//64)
            self.op[part]["ceiling"]=ceiling(raw,dict(grid=grid,threads=block))

    def test_bind(self):
        bind_hip(self.op,self.elf)
        for field,value in (("program","f"*64),("symbol","wrong"),("lds",512),("grid_waves",0)):
            table=deepcopy(self.op)
            table["producttail"]["ceiling"][field]=value
            with self.assertRaises(AssertionError):bind_hip(table,self.elf)
        table=deepcopy(self.op)
        table["producttail"]["reported"]["lds"]=0
        with self.assertRaises(AssertionError):bind_hip(table,self.elf)

    def test_grid(self):
        cap=self.op["productgate"]["ceiling"]
        for field,value in (("groups",128),("threads",512),("lds",512),("blocks_per_cu",2)):
            with self.assertRaises(AssertionError):
                ceiling({**cap,field:value},dict(threads=128,grid=768))


if __name__=="__main__": unittest.main()
