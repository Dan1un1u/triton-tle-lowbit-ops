"""CPU-only invariants of the producer/consumer and published timing contracts."""
import contextlib
from copy import deepcopy
import io
import struct
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / "research/pv_p800"
PREFILL = ROOT / "src/lowbit_ops/backends/kunlun_p800/prefill"
with patch.object(sys, "path", [str(LAB), str(PREFILL), *sys.path]):
    import evidence
    import fixed_report
    import pv_features as f
    import pv_robust
    import replay_case
    import stack_summary


class PvPanelContract(unittest.TestCase):
    def test_policy_never_selects_prefix_or_causal_history(self):
        for policy in (24, 25, 26, 27, 28, 29, 30, 31):
            with patch.object(f, "POLICY", policy):
                self.assertEqual(len(f.budget_matrix(policy)), 48)
                for layer in range(48):
                    for ctx in (24576, 32768):
                        spans = f.intervals(layer, ctx)
                        self.assertEqual(len(spans), 4)
                        for start, length in spans:
                            self.assertTrue(1 <= start)
                            self.assertLessEqual(640 * (start + length), ctx - 8192)
                        self.assertEqual(tuple(n for _, n in spans for _ in range(8)),
                                         f.decoded_budgets(layer, ctx))

    def test_safe_filters_only_marginal_layer_budgets(self):
        expected_zero = 0
        changed = 0
        for old, new in zip(f.budget_matrix(26), f.budget_matrix(29)):
            for shift in (0, 12):
                prev = tuple((z >> shift) & 4095 for z in old)
                now = tuple((z >> shift) & 4095 for z in new)
                self.assertEqual(struct.unpack('<4f', struct.pack('<4f', *new)), new)
                self.assertTrue(all(0 <= z < 1 << 24 for z in new))
                marginal = sum(z & 63 for z in prev) <= 2
                self.assertEqual(now, (0, 0, 0, 0) if marginal else prev)
                changed += int(now != prev)
                expected_zero += int(not any(now))
        self.assertGreater(changed, 0)
        self.assertLess(expected_zero, 96)
        self.assertFalse(any(map(any, f.budget_matrix(24))))

    def test_control_is_one_runtime_change(self):
        ref, opts = replay_case.PLANS["joined0"]
        for name, policy in (("joined", 26), ("safe", 29)):
            rev, flags = replay_case.PLANS[name]
            self.assertEqual(ref, rev)
            self.assertEqual(opts.replace("--policy 24", f"--policy {policy}"), flags)
            self.assertIn("--ingress 3", flags)

    def test_task_count_and_pairing(self):
        for ctx in (24576, 32768):
            tasks = list(stack_summary.tasks(ctx))
            self.assertEqual(sum(q == 1024 for _, _, q, _ in tasks), 224)
            self.assertEqual(sum(q == 512 for _, _, q, _ in tasks), 64)
            for h in range(4):
                self.assertEqual(sum(q for _, head, q, _ in tasks if head == h), 8192*8)
            self.assertTrue(all(t <= 512 and t % 64 == 0 for _, _, _, t in tasks))

    def test_name_is_not_silently_defaulted(self):
        self.assertEqual(f.layer_number("model.layers.17.self_attn.attn"), 17)
        for bad in (None, "model.block.x"):
            with self.assertRaises(ValueError):
                f.layer_number(bad)
        with self.assertRaises(AssertionError):
            f.layer_number(48)


class AuditTest(unittest.TestCase):
    def test_graph_option_and_actual_kernel(self):
        cfg = {"completed": True, "input_tokens": 32768, "output_tokens": 128,
               "effective_graph_mode": "FULL_DECODE_ONLY", "device_uuid": "stub",
               "options": dict(max_num_seqs=1, tensor_parallel_size=1,
                               max_num_batched_tokens=8192, enable_chunked_prefill=True,
                               enable_prefix_caching=False, enforce_eager=False)}
        self.assertEqual(evidence.verify_options(cfg), evidence.ident("stub"))
        cfg["options"]["max_num_batched_tokens"] = 32768
        with self.assertRaises(AssertionError):
            evidence.verify_options(cfg)
        good = dict(long_mixed_launches=dict(evidence.LONG),
                    long_history_binaries=dict.fromkeys(evidence.LONG, evidence.STEM),
                    long_history_sha256=dict.fromkeys(evidence.LONG, evidence.FROZEN))
        evidence.validate_history(good, evidence.FROZEN)
        for name, bad in (("long_mixed_launches", 48),
                          ("long_history_binaries", "fallback"),
                          ("long_history_sha256", "unused")):
            row = deepcopy(good)
            row[name]["24576"] = bad
            with self.assertRaises(AssertionError):
                evidence.validate_history(row, evidence.FROZEN)

    def test_independent_config_medians(self):
        sample = dict(board="same", version="v", request="request", mode="graph",
                      n=9, seconds=[[4., 2., 6.01]]*9,
                      medians=dict(zip(evidence.METRICS, [4., 2., 6.01])))
        records = {k: dict(formal=deepcopy(sample)) for k in ("bf16", "w8a8", "frozen")}
        records["frozen"]["formal"].update(audited_rows=18, internal_route="candidate",
                launches_per_request=evidence.LONG, early_per_request=evidence.EARLY,
                k640=evidence.FROZEN, early_sha="f"*64)
        with contextlib.redirect_stdout(io.StringIO()):
            report = fixed_report.summarize(records)
            self.assertEqual(report["summary"]["frozen"]["vs_bf16"]["wall_s"], 1.)
            for k, value in (("board", "other"), ("internal_route", "stock"),
                             ("k640", "f"*64), ("n", 8), ("audited_rows", 17)):
                bad = deepcopy(records)
                bad["frozen"]["formal"][k] = value
                with self.assertRaises(AssertionError):
                    fixed_report.summarize(bad)


if __name__ == "__main__":
    unittest.main()
