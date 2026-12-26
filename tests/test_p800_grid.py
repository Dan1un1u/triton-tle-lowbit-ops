"""CPU checks of the restricted launcher; hardware checks use grid_variants.py."""
import ast
from pathlib import Path
from unittest import TestCase
from unittest.mock import MagicMock

LAB=Path(__file__).resolve().parents[1]/"research/pv_p800"
KERNEL=LAB.parents[1]/"src/lowbit_ops/backends/kunlun_p800/prefill/pv_targeted.py"


def launch(*args,**kwargs):
    tree=ast.parse(KERNEL.read_text(encoding="utf8"))
    fn,=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="lane_launch"]
    env={}
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(KERNEL),"exec"),env)
    return env["lane_launch"](*args,**kwargs)


class TestRestrictedLaunch(TestCase):
    def test_key_preserves_meta_and_launch_preserves_exact_count(self):
        for unit,grid in (((1,1,96),(1,11,96)),((1,1,128),(1,11,128)),((4,),(44,1,1)),((128,),(1408,1,1))):
            fn=MagicMock()
            compiled=MagicMock(spec=["__getitem__"])
            fn.run.return_value=compiled
            # A pointer argument, two constexprs and a compiler flag.
            params=object(),24576,96
            self.assertIs(launch(fn,unit,11,*params,bind=True,num_stages=1),compiled)
            fn.run.assert_called_once_with(*params,grid=unit,warmup=True,num_stages=1)
            compiled.__getitem__.assert_called_once_with(grid)
            compiled.__getitem__.return_value.assert_called_once_with(*params)
            fn.__getitem__.assert_not_called()

    def test_no_binding_for_the_original_path(self):
        fn=MagicMock()
        launch(fn,(128,),29,9,enable_fp_fusion=False)
        fn.run.assert_not_called()
        fn.__getitem__.assert_called_once_with((3712,))
        fn.__getitem__.return_value.assert_called_once_with(9,enable_fp_fusion=False)

    def test_no_unsupported_geometry(self):
        for unit,n in (((3,),2),((1,2,128),5),((1,1,64),2),((1,1,96),33),((4,),0)):
            fn=MagicMock()
            with self.assertRaises(AssertionError):
                launch(fn,unit,n,9,bind=True)
            fn.run.assert_not_called()
