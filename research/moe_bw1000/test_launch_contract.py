"""Exercise the real wrapper and cache logic without relying on accelerator access.

The synthetic HIP records test only argument flow, scoping and dispatch counts.
They do not supply evidence for peak occupancy, performance or numerical behavior.
"""
from collections import namedtuple
from contextlib import contextmanager
import sys
from types import SimpleNamespace as Box
import unittest
from unittest.mock import patch

import ffn_budget as b


Meta=namedtuple("Meta","target num_warps num_ctas shared")
def pack(m):
    return (m.num_warps,m.num_ctas,m.shared)


class Template:
    """A fake cached backend object. Its cloned launcher reads packed_metadata."""
    def __init__(self,role,sink):
        self.role=role
        self.sink=sink
        self.name,self.blocks,shared,*_=b.PROGRAM[role]
        self.metadata=Meta(Box(arch="gfx936",warp_size=64),4,1,shared)
        self.packed_metadata=pack(self.metadata)
        self.asm={"hsaco":b"placeholder"}
        self.kernel=self.asm["hsaco"]
        self.n_spills=0
        self.module,self.function=object(),object()
        self.warmed=[]

    def warmup(self,*args,grid,**kw):
        self.warmed.append((grid,kw))
        return self

    def __getitem__(self,grid):
        assert grid==(self.blocks,1,1)
        return lambda *args:self.sink.append((self.role,self.function,self.packed_metadata,args))


@contextmanager
def kernel_stubs():
    def occ(k,threads,n):
        assert threads==256
        blocks=min(b.PROGRAM[k.role][3],65536//n)
        return dict(blocks_per_cu=blocks,waves_per_cu=blocks*4)
    sink=[]
    real={r:Template(r,sink) for r in b.ROLES}
    def host(r):
        return Box(**{real[r].name:real[r]})
    modules={"triton.compiler.compiler":Box(make_backend=lambda target:Box(pack_metadata=pack)),
             "torch":Box(cuda=Box(is_current_stream_capturing=lambda:False)),
             "ffn_isa":Box(occupancy=occ),"moe_next":Box(binary_id=lambda obj:b.program(obj.role)),
             "ffn_pitch":host("post"),"ffn_step_device":host("encode"),
             "mix_live":host("joint"),"mix_norm":host("joint")}
    b.qualify.cache_clear()
    b.retain.cache_clear()
    with patch.dict(sys.modules,modules):
        try:yield real,sink,modules
        finally:
            b.qualify.cache_clear()
            b.retain.cache_clear()
            assert b._lab_post is None


def submit(call,marker,role):
    constants={"post":(2048,1.e-6,2112),"joint":(1.,6,True),"encode":(16,True)}[role]
    opt={} if role=="post" else {"num_stages":1}
    return call[(b.PROGRAM[role][1],)](marker,*constants,num_warps=4,enable_fp_fusion=False,**opt)


class Dispatch(unittest.TestCase):
    def test_cached_program_and_scoped_occupancy(self):
        with kernel_stubs() as (real,sink,modules):
            for i in (0,3,1,2,3,0):
                policy=b.POLICIES[i]
                s=b.Session(b.expected(policy),False)
                for role,n in b.VISITS.items():
                    owner,attr,call=s.switches[role]
                    self.assertIs(getattr(owner,attr),call)
                    for j in range(n):
                        marker=object()
                        obj=submit(call,marker,role)
                        self.assertIs(obj is real[role],role=="joint")
                        name,fn,packed,args=sink[-1]
                        self.assertEqual((name,fn),(role,real[role].function))
                        self.assertEqual(packed,(4,1,b.request(policy,role)["dynamic_lds"]))
                        self.assertIs(args[0],marker)
                result={}
                s.finish(result)
                self.assertEqual(result["wave_budget"],dict(**b.expected(policy),calls=b.VISITS))
                for role,(owner,attr,_) in s.switches.items():
                    self.assertIs(getattr(owner,attr),real[role])
                    self.assertEqual(real[role].packed_metadata,(4,1,b.PROGRAM[role][2]))
                    self.assertEqual(len(real[role].warmed),len(sink)//sum(b.VISITS.values()))
            self.assertEqual(b.qualify.cache_info().misses,6)

    def test_lab_control_does_not_use_selected_post(self):
        with kernel_stubs() as (real,sink,modules):
            s=b.Session(b.expected("norm4-code3"),True)
            self.assertIs(modules["ffn_pitch"]._rmsnorm_pitch,real["post"])
            self.assertIs(s.switches["post"][2],b._lab_post)
            self.assertIs(modules["mix_live"]._merged_norm,real["joint"])
            for role in b.ROLES:
                handle=submit(s.switches[role][2],object(),role)
                self.assertIsNot(handle,real[role])
                self.assertIs(handle.function,real[role].function)
            lab=dict(binaries={"p_duet":{"rms":b.program("post"),"encode":b.program("encode")}},
                     norm={"rowparity":b.program("joint")})
            s.finish(lab)
            self.assertEqual(b.lab_request(lab),b.expected("norm4-code3"))

    def test_wrong_kernel_parameters_refused(self):
        with kernel_stubs() as (real,sink,modules):
            call=b.Launch(real["encode"],"encode",b.expected("norm4"),False)
            with self.assertRaises(AssertionError):call[(8192,)]
            with self.assertRaises(AssertionError):
                call[(4096,)](None,16,False,num_warps=4,enable_fp_fusion=False)
            with self.assertRaises(AssertionError):
                call[(4096,)](None,16,True,num_warps=4,enable_fp_fusion=True)
            with self.assertRaises(AssertionError):
                call[(4096,)](None,16,True,num_warps=2,enable_fp_fusion=False)
            self.assertEqual(sink,[])


if __name__=="__main__":unittest.main()
