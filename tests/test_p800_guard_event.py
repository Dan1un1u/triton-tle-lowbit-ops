"""The guard transfer must precede normalization without exposing partial host data."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

BACKEND=Path(__file__).resolve().parents[1]/"src/lowbit_ops/backends/kunlun_p800/prefill"


class EarlyFlags(unittest.TestCase):
    def test_readback_order_and_ownership(self):
        source=BACKEND/"compact_live.py"
        tree=ast.parse(source.read_text(encoding="utf8"))
        fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="_overlap_readback"]
        timeline=[]

        class Host:
            def __init__(self,other,device,pin_memory):
                assert device=="cpu" and pin_memory
                self.other=other
            def copy_(self,other,non_blocking):
                assert non_blocking and self.other is other
                timeline.append("d2h")

        class Event:
            def __init__(self,enable_timing):
                assert not enable_timing
            def record(self):
                timeline.append("fence")
            def synchronize(self):
                timeline.append("wait_transfer")

        def compute(*,before_normalize):
            timeline.append("ranges")
            before_normalize()
            timeline.append("normalize")

        env=dict(torch=SimpleNamespace(empty_like=Host,cuda=SimpleNamespace(Event=Event)))
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),"exec"),env)
        x,y=object(),object()
        a,b=[env["_overlap_readback"](compute,z) for z in (x,y)]
        self.assertIsNot(a,b)
        self.assertIs(a.other,x)
        self.assertIs(b.other,y)
        self.assertEqual(timeline,["ranges","d2h","fence","normalize","wait_transfer"]*2)

    def test_callback_follows_last_guard_producer(self):
        source=BACKEND/"compact_full.py"
        tree=ast.parse(source.read_text(encoding="utf8"))
        candidates=[node for node in ast.walk(tree) if isinstance(node,ast.FunctionDef)
                    and node.name=="run" and "before_normalize" in [arg.arg for arg in node.args.kwonlyargs]]
        self.assertEqual(len(candidates),1)
        calls={n.func.id:n.lineno for n in ast.walk(candidates[0])
               if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
        self.assertLess(calls["matrices"],calls["ranges"])
        self.assertLess(calls["ranges"],calls["before_normalize"])
        self.assertLess(calls["before_normalize"],calls["contiguous_torch"])
