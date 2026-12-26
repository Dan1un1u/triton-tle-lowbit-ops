"""The same host trace adapter must work before and after asynchronous flags."""
import ast
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "src/lowbit_ops/backends/kunlun_p800"
TOOLS = ROOT / "benchmarks/kunlun_p800/harness"


class RemoveScopes(ast.NodeTransformer):
    def visit_With(self, node):
        node = self.generic_visit(node)
        expr = node.items[0].context_expr
        if (len(node.items) == 1 and isinstance(expr, ast.Call)
                and ast.unparse(expr.func) == "torch.cuda.nvtx.range"
                and isinstance(expr.args[0], ast.Constant)
                and expr.args[0].value.startswith("P800_SCOPE_")):
            return node.body
        return node


class ProfileHooks(unittest.TestCase):
    def test_scope_adapter_does_not_move_calls_or_change_control_flow(self):
        for overlap in (False, True):
            with self.subTest(overlap=overlap), tempfile.TemporaryDirectory() as folder:
                stage = Path(folder)
                package = stage / "shared/backends/kunlun_p800"
                package.mkdir(parents=True)
                for name in ("prefill_scale_guard.py", "packed_moe.py"):
                    shutil.copyfile(BACKEND / name, package / name)
                shutil.copyfile(TOOLS / "model_timeline.py", stage / "model_timeline.py")
                compact = stage / "compact_live.py"
                text = (BACKEND / "prefill/compact_live.py").read_text(encoding="utf-8")
                if not overlap:
                    # Emulate older checkout without requiring Git history in CI.
                    text = text[:text.index("def _overlap_readback(")] + text[text.index("def run_tail("):]
                    text = (text[:text.index("    if GUARD_OVERLAP:")]
                            + "    compute()\n    flags = guard.cpu()\n"
                            + text[text.index('    if os.environ.get("FLAGOS_P800_PREFILL_REPAIR_FAST_PLAN"'):])
                compact.write_bytes(text.encode())
                subprocess.run([sys.executable, "-B", "-X", "utf8", TOOLS / "apply_scope_profile.py"],
                               cwd=stage, check=True)
                new = compact.read_text(encoding="utf-8")
                self.assertEqual(new.count("P800_SCOPE_FLAG_EARLY_ISSUE"), int(overlap))
                for name in ("COMPACT_COMPUTE_SUBMIT", "RANGE_FLAGS_READ"):
                    self.assertEqual(new.count("P800_SCOPE_" + name), 1 + int(overlap))
                original = ast.dump(ast.parse(text))
                stripped = ast.dump(RemoveScopes().visit(ast.parse(new)))
                self.assertEqual(original, stripped)
