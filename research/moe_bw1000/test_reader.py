import unittest
from ffn_hcu_reader import verify,address,change


def execute(sequence,source):
    q={"v0":source}
    def arg(x):return q[x] if x.startswith("v") else int(x,0)
    for op in sequence:
        name,d,a,b=op.replace(",","").split()
        a,b=arg(a),arg(b)
        if name=="v_lshrrev_b32_e32":q[d]=b>>a
        elif name=="v_lshlrev_b32_e32":q[d]=b<<a
        elif name=="v_and_b32_e32":q[d]=a&b
        elif name=="v_or_b32_e32":q[d]=a|b
        elif name=="v_xor_b32_e32":q[d]=a^b
        else:raise ValueError(name)
    return q["v1"]


class Reader(unittest.TestCase):
    def test_mapping(self):
        for d in (11,12):
            for fold in (False,True):
                q=verify(d,fold)
                self.assertEqual(q["reads"],4096)
                self.assertEqual(q["continuous8"],8 if fold else 4)
                self.assertEqual(q["split8"],8 if fold else 4)
                z=1<<(d+2)
                self.assertEqual(set(range(0,z,8)),{address(i,d,fold) for i in range(0,z,8)})

    def test_generation(self):
        for d in (11,12):
            for fold in (False,True):
                for writing in (False,True):
                    cmds=change("v0","v1",d,writing,fold,"v2","v3")
                    for i in range(0,1<<(d+2),8):
                        if writing and (i^(i>>4))&8:continue
                        if not writing and i&(1<<d):continue
                        self.assertEqual(execute(cmds,i),address(i,d,fold))


if __name__=="__main__":unittest.main()
