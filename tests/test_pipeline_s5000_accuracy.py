"""CPU-only regression cases for the R44 member workspace and its two axes."""
from collections import Counter
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "src/lowbit_ops/backends/mthreads_s5000/r44"
RECIPE = ROOT / "recipes/qwen3_30b_a3b/pipelines/mthreads_s5000.json"
VARIANTS = json.loads(RECIPE.read_bytes())["workspace"]["variants"]
BASE = VARIANTS["crestfront"].replace("-crestfront-", "-")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


policy = load("pv_accuracy", WORK / "pv_accuracy.py")
member = load("member_run", ROOT / "benchmarks/member_run.py")
workspace = load("pipeline_workspace", ROOT / "benchmarks/pipeline_workspace.py")


class PolicyTests(unittest.TestCase):
    def test_status_quo_and_independent_axes(self):
        self.assertEqual(set(VARIANTS), {"front", "crest", "crestfront"})
        self.assertIsNone(policy.policy(BASE))
        self.assertFalse(policy.window("fp16-only"))
        launcher = ("h=" + BASE + "\ndouble=${h/-k3-v3-/-}\n").encode()
        for key, name in VARIANTS.items():
            self.assertEqual(policy.policy(name), key)
            self.assertEqual(policy.policy(name.replace("-vendor-", "-")), key)
            self.assertEqual(policy.window(name), key != "crest")
            chosen = workspace.history_variant(launcher, name)
            self.assertEqual(chosen, launcher + f"h={name}\n".encode())
        for broken in ("e4-crest-epi-g1x0", VARIANTS["crest"].replace("-crest-", "-front-crest-"),
                       VARIANTS["front"].replace("-k3-", "-k2-")):
            with self.assertRaises(ValueError):
                policy.policy(broken)

    def test_single_rebase_site_and_full_warp_shuffle(self):
        fragment = """peak_any
        if (peak > __float_as_uint(limit)) {
          int shift = int(peak>>23) - 127 - 5;
          const float factor = __uint_as_float((127-shift)<<23);
          row_max(i) += float(shift);
          row_sum(i) *= factor;"""
        result = policy.crest_softmax(fragment)
        self.assertLess(result.index("__shfl_xor_sync"), result.index("if (pivot_active)"))
        self.assertIn("__fdividef(32.f, pivot)", result)
        self.assertIn("row_sum(i) *= factor", result)
        for broken in (fragment * 2, fragment.replace("peak_any", ""), result):
            with self.assertRaises(ValueError):
                policy.crest_softmax(broken)

    def test_adaptive_suite_covers_the_right_192_slots(self):
        with patch.dict(sys.modules, {"pv_accuracy": policy, "protection": SimpleNamespace(select=None)}):
            suite = load("r44_suite", WORK / "contract_suite.py")
        for early in (False, True):
            rows = list(suite.cases(True, True, early))
            self.assertEqual(len({(c, l) for c, l, _, _ in rows}), 192)
            self.assertEqual(Counter(c for c, _, k, _ in rows if k == "pv"),
                             {16384: 33 if early else 45, 24576: 45, 32768: 45})
            for ctx, layer, kind, _ in rows:
                fp = ctx == 8192 or layer in (4, 14, 45) or (early and ctx == 16384 and layer < 13)
                self.assertEqual(kind, "fp16" if fp else "pv")
            sample = list(suite.cases(True, False, early))
            self.assertEqual(len(sample), 27 if early else 28)
            self.assertEqual(sum("adaptive" in arms for *_, arms in sample), 16)


def binding_module():
    """A new worker with no hardware dependencies. Count actual PV launches."""
    package = ModuleType("isolated_r44")
    package.__path__ = []
    native = SimpleNamespace(history_calls={})
    parts = object()
    events = []

    class Wrapper:
        def __init__(self, args, *rest):
            self.ctx, self.layer = args[-2], args[2].layer
            self.parts = parts
            self.meta = SimpleNamespace(clone=lambda: self.layer)

        def calibrate(self):
            events.append(("calibrate", self.layer, self.ctx, type(self).__name__))

        def run(self, out, meta=None):
            if self.ctx == 16384:
                self.calibrate()
            elif meta != self.layer:
                raise AssertionError("Wrong layer's V metadata")
            events.append(("low", self.layer, self.ctx))

    class ZeroCenter(Wrapper):
        pass

    class Float(Wrapper):
        def run(self, out):
            events.append(("float", self.layer, self.ctx))

    mods = {"isolated_r44": package, "isolated_r44.pv_accuracy": policy,
            "isolated_r44.runtime": SimpleNamespace(Workspace=Wrapper, entries=None),
            "isolated_r44.headroom": SimpleNamespace(Scaled=Wrapper),
            "isolated_r44.v_policy": SimpleNamespace(ZeroCenter=ZeroCenter),
            "torch": SimpleNamespace(bfloat16="bf16"),
            "backends.mthreads_s5000": SimpleNamespace(native_prefill_experiment=native, portable_runtime=None)}
    return mods, native, parts, Float, events


class BindingTests(unittest.TestCase):
    def simulate(self, variant, matched=False):
        mods, native, parts, fp, events = binding_module()
        with patch.dict(sys.modules, mods):
            impl = load("isolated_r44.serving", WORK / "serving.py").Binding
            binding = impl.__new__(impl)
            binding.name = variant
            binding.guard = binding.adaptive = True
            binding.fp_only = False
            binding.range_layers = (4, 14, 22, 23, 24, 25)
            binding.libs = binding.fplib = parts
            binding.fp_ws, binding.guard_paths = fp, ()
            binding.tail = binding.history = None
            binding.hashes = binding.fp_hashes = []
            binding.cfg = {"block": 1, "cols": 1}
            binding.begin("matched" if matched else "candidate", [4, 14, 45])
            tensor = SimpleNamespace(is_contiguous=lambda: True, dtype="bf16")
            q = SimpleNamespace(codes=tensor, scales=tensor)
            k = SimpleNamespace(page_head_major=True)
            for ctx in policy.LENGTHS:
                for layer in range(48):
                    v = SimpleNamespace(page_transposed=True, layer=layer,
                                        codes=SimpleNamespace(data_ptr=lambda: layer))
                    self.assertTrue(binding(q, k, v, None, None, None, tensor, ctx, None))
            result = binding.finish()
            self.assertEqual(native.history_calls, dict.fromkeys(policy.LENGTHS, 48))
            self.assertFalse(binding.centers)
        return result, events

    def test_delayed_layers_keep_calibration_without_double_pv(self):
        for name in (BASE, *VARIANTS.values()):
            pv, events = self.simulate(name)
            early = name in (VARIANTS["front"], VARIANTS["crestfront"])
            self.assertEqual(Counter(e[0] for e in events),
                             {"calibrate": 45, "low": 123 if early else 135, "float": 69 if early else 57})
            self.assertEqual([e[2] for e in events if e[0] == "calibrate"], [16384] * 45)
            self.assertIn(("calibrate", 0, 16384, "ZeroCenter"), events)
            if early:
                policy.check_window(json.loads(json.dumps(pv)))
        pv, events = self.simulate(VARIANTS["crestfront"], matched=True)
        self.assertTrue(pv["matched"])
        self.assertEqual(Counter(e[0] for e in events), {"float": 192})

    def scan_record(self, name):
        record, _ = self.simulate(name)
        row = json.loads(json.dumps(record))
        # Encode the layer in the numerator to catch a misplaced FP16 value.
        for prefix in ("", "fp_"):
            row[prefix + "scan"] = {
                ctx: [[layer + 1., 1.e6] for layer in layers]
                for ctx, layers in row[prefix + "used"].items()
            }
        return row

    def points(self, row):
        # The runner normally supplies the archived input list and CLI helpers.
        # Exercise the actual CPU reducer without staging or installing NumPy.
        modules = {"audit": SimpleNamespace(read=None), "pv_accuracy": policy,
                   "stats": SimpleNamespace(STRATA={}, DRAWS=0, SEED=0, interval=None, validate=None),
                   "verify_stage": SimpleNamespace(check_graph_samples=None), "numpy": SimpleNamespace()}
        with patch.dict(sys.modules, modules), patch.object(Path, "read_text", return_value=""):
            analysis = load("scan_analysis", WORK / "adaptive_analysis.py")
            return analysis.points([(7, row)], [4, 14, 45])

    def test_scan_reduces_192_layer_chunks_with_their_actual_protection(self):
        for name in (VARIANTS["crestfront"], VARIANTS["front"], VARIANTS["crest"], BASE):
            with self.subTest(name=name):
                row = self.scan_record(name)
                early = name in (VARIANTS["front"], VARIANTS["crestfront"])
                row["fp_scan"]["16384"][-1] = [100., 1.e6]
                summary = self.points(row)
                self.assertEqual(summary["full"]["n"], 192)
                self.assertEqual(summary["active"]["n"], 123 if early else 135)
                self.assertEqual(summary["floating"]["n"], 69 if early else 57)
                self.assertEqual(summary["floating"]["worst"], [7, 45, 16384])
                self.assertEqual(summary["layers"][12]["n"], 2 if early else 3)
                self.assertEqual(summary["layers"][13]["n"], 3)
                self.assertNotIn(4, summary["layers"])

    def test_scan_rejects_swapped_16k_layers_and_malformed_norms(self):
        row = self.scan_record(VARIANTS["crestfront"])
        wrong = deepcopy(row)
        wrong["fp_used"]["16384"][12] = 13
        wrong["used"]["16384"][0] = 12
        with self.assertRaises(AssertionError):
            self.points(wrong)
        for key in ("fp_scan", "scan"):
            for defect in ("short", "extra", "nan"):
                with self.subTest(key=key, defect=defect):
                    wrong = deepcopy(row)
                    if defect == "short":
                        wrong[key]["16384"].pop()
                    elif defect == "extra":
                        wrong[key]["40960"] = []
                    else:
                        wrong[key]["16384"][0][0] = float("nan")
                    with self.assertRaises(AssertionError):
                        self.points(wrong)

    def test_wrong_layers_are_rejected_even_if_counts_match(self):
        pv, _ = self.simulate(VARIANTS["crestfront"])
        for key in ("used", "fp_used", "zero_center", "v_range16"):
            wrong = deepcopy(pv)
            wrong[key][24576][0] = 43
            with self.assertRaises(AssertionError):
                policy.check_window(wrong)
        pv["postponed"] = []
        with self.assertRaises(AssertionError):
            policy.check_window(pv)


class DevelopmentTests(unittest.TestCase):
    def test_dev64_is_bound_to_the_board_operator_and_development_set(self):
        import hashlib
        from contextlib import redirect_stdout
        from io import StringIO
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            pv = tree / "research/s5000_pv"
            pv.mkdir(parents=True)
            (tree / "run.sh").write_text("g=fp-guard\nwriter=writer-v1\n")
            keys = [f"{i:064x}" for i in range(384)]
            (pv / "request_ids.txt").write_text("\n".join(keys))
            env = dict(GPU="3", PV_RUN="demo", PV_INPUTS=td, FLAGOS_S5000_ROOT=td,
                       PV_SCRATCH=td, S5000_PREVIOUS_FROM="contaminated")
            job = {"launcher": "run.sh"}
            name = VARIANTS["crestfront"]
            op = dict(gpu=3, proof=dict(variant=name), guard=dict(variant="fp-guard"))
            data = json.dumps(op).encode()
            (tree / "op.json").write_bytes(data)
            (tree / "ir.json").write_text("{}")
            (tree / "op-output.json").write_text(json.dumps(dict(timing_sha256=hashlib.sha256(data).hexdigest())))
            with self.assertRaisesRegex(ValueError, "same card"):
                member.dev64(tree, job, dict(env, GPU="1"), name)
            with patch("subprocess.check_output", return_value="3 MTT S5000 |1% 1MiB"):
                with self.assertRaisesRegex(ValueError, "busy"):
                    member.dev64(tree, job, env, name)
            rows = [dict(index=i, domain=d, correct=i<32, token_f1=float(i<32), fields=0.75,
                         mode="candidate", input_hash=keys[i])
                    for i,d in enumerate(["hotpot"]*32+["squad"]*16+["lookup"]*16)]

            def run(cmd, **kw):
                self.assertNotIn("S5000_PREVIOUS_FROM", kw["env"])
                if cmd[2].name == "proof_chain.py":
                    return
                self.assertEqual(cmd[2].name, "launch.py")
                self.assertEqual(cmd[cmd.index("--count")+1], "64")
                self.assertEqual(cmd[cmd.index("--first")+1], "0")
                self.assertEqual(Path(kw["env"]["S5000_ATTENTION_FROM"]).name, name)
                dest = tree / "reports" / cmd[3]
                dest.mkdir(parents=True)
                (dest / "exit-status").write_text("0")
                parts = [dict(first=0, warmup=4, count=64), *([{}]*4), *rows, dict(completed=True)]
                (dest / "requests.jsonl").write_text("\n".join(map(json.dumps, parts)))

            output = StringIO()
            with patch("subprocess.check_output", return_value="3 MTT S5000 |0% 0MiB(81920MiB)"), \
                    patch("subprocess.run", side_effect=run) as command, redirect_stdout(output):
                member.dev64(tree, job, env, name)
                self.assertEqual(command.call_count, 2)
                self.assertIn("macro EM 33.33% | QA F1 50.00% | fields 75.00%", output.getvalue())
                with self.assertRaisesRegex(ValueError, "fresh run"):
                    member.dev64(tree, job, env, name)
                rows[-1]["input_hash"] = keys[64]
                with self.assertRaisesRegex(ValueError, "fixed 64"):
                    member.dev64(tree, job, dict(env, PV_RUN="other"), name)
                self.assertEqual(command.call_count, 3)
