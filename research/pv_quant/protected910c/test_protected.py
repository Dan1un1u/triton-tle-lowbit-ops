"""Small CPU-only checks for the research branch. No devices or weights required."""

import importlib.util
import math
import runpy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import audit
import continuation
import document_proof
import evidence
import live
import longbench
from kernels import lower_c8_paged_int8_pv as schedule


class Integrity(unittest.TestCase):
    def test_repeated_retrieval_uses_the_prompt_as_sampling_unit(self):
        from confirm_quality import prompt_scores

        def record(label, n):
            return {
                "input_token_sha256": label,
                "guard": {"correct": n, "exact": n == 8},
                "frozen": {"correct": 7, "exact": False},
                "inner16": {"correct": 6, "exact": False},
            }

        primary = [[record("a", n), record("b", 6)] for n in (6, 7, 8)]
        reserve = [[record("c", 8), record("d", 7)] for _ in range(3)]
        rates = prompt_scores([primary, reserve])
        self.assertEqual(rates["correct_pp"]["n"], 4)
        self.assertAlmostEqual(rates["correct_pp"]["delta"], 0)
        self.assertAlmostEqual(rates["exact_pp"]["delta"], 100 / 3)
        self.assertAlmostEqual(rates["guard_minus_inner16_correct_pp"]["delta"], 12.5)
        first = prompt_scores([primary, reserve], first_only=True)
        self.assertEqual(first["correct_pp"]["delta"], -3.125)
        self.assertEqual(first["exact_pp"]["delta"], 25)
        for wrong in (primary[:2], primary + [primary[-1]], primary[:2] + [[]]):
            with self.assertRaises(AssertionError):
                prompt_scores([wrong])
        with self.assertRaises(AssertionError):
            prompt_scores([primary, primary])
        primary[2].reverse()
        with self.assertRaises(AssertionError):
            prompt_scores([primary])

    def test_expected_profile_files_and_extra_comparisons(self):
        from verify_counters import expected

        for extra, n, files in ((False, 6, 78), (True, 13, 192)):
            plans = list(expected(extra))
            self.assertEqual(len(dict(plans)), n)
            self.assertEqual(len(plans), n)
            self.assertEqual(sum(2 * k for _, k in plans), files)

    def test_prefill_profile_must_share_uninstrumented_objects(self):
        import confirm_quality as quality

        cfg = {"sha": "a", "inner_sha": "b"}
        default = dict.fromkeys(quality.SAME)
        default.update(completed=True, trajectory_sha256="tokens", samples=[1], pv=cfg)
        run = dict(default, samples=[2], pv=cfg | {"observe_segments": True})
        check = mock.Mock()

        def inspect():
            return quality.segmented_replay(run, default, "m", "t", check)

        with (
            mock.patch("segment_probe.report", return_value="ok"),
            mock.patch("audit.model", return_value={"repeats_of_each_order": 1}),
        ):
            self.assertEqual(inspect()["events"], "ok")
            check.assert_called_once_with(run, "m", "t")
            run["pv"]["inner_sha"] = "other"
            with self.assertRaises(AssertionError):
                inspect()
            run["pv"]["inner_sha"] = "b"
            run["samples"] = default["samples"]
            with self.assertRaises(AssertionError):
                inspect()

    def test_fresh_bf16_must_keep_the_identical_w8a8_pair(self):
        import schedule_evidence

        trials = ("boost_model", "boost_model_repeat")
        data = {
            "scheduled_bf16": {"fixed": [{"wall_s": 3.2}]},
            "adjacent_base": {"fixed": [{"wall_s": 3.0}, {"wall_s": 3.1}]},
            **{t: {} for t in trials},
        }

        def ref(time):
            return {
                "wall_s": {
                    "bf16_ms": time,
                    "guard_x": time / 2500,
                    "frozen_x": time / 2700,
                }
            }

        result = {
            "edge_comparison": {t: {"bf16": ref(3200)} for t in trials},
            "edge_schedule": {t: {} for t in trials},
        }

        def verify():
            return schedule_evidence.adjacent_bf16(
                data, result, lambda *args, **kwargs: ref(3050)
            )

        output = verify()
        self.assertEqual(output["boost_model"]["wall_s"]["bf16_range_ms"], [3000, 3100])
        result["edge_comparison"][trials[1]]["bf16"]["wall_s"]["guard_x"] = 1
        with self.assertRaises(AssertionError):
            verify()
        result["edge_comparison"][trials[1]]["bf16"] = ref(3200)
        data["adjacent_base"] = data["scheduled_bf16"]
        with self.assertRaises(AssertionError):
            verify()

    def test_final_profiles_bind_all_three_lengths(self):
        from verify_counters import expected

        full = list(expected(include_final=True))
        self.assertEqual(full, list(expected(True, True)))
        self.assertEqual(len(full), 17)
        self.assertEqual(len(dict(full)), len(full))
        self.assertEqual(sum(2 * count for _, count in full), 234)
        self.assertEqual(
            set(full) - set(expected(True)),
            {(f"boost_{ctx}", 5) for ctx in (16384, 24576, 32768)}
            | {("edge_fixed_timing", 6)},
        )

    def test_profile_requires_raw_complete_replays(self):
        import hashlib

        from verify_counters import verify_kernel

        name = "token_prefill_carried_1"
        header = "Name,Duration(us),aiv_vec_time(us)\n"
        rows = [f"{name},{x},{x + 1}" for x in (5, 2, 3)]
        rows.insert(1, "write_c8,33,21")
        meta = {
            "count": 3,
            "median_counters": {"Duration(us)": 3, "aiv_vec_time(us)": 4},
        }
        field = {"kernels": {name: meta}}

        def check(values):
            blob = (header + "\n".join(values)).encode("utf-8-sig")
            field["sha256"] = hashlib.sha256(blob).hexdigest()
            return verify_kernel(blob, field)

        self.assertEqual(check(rows), (3, 2))
        with self.assertRaisesRegex(ValueError, "checksum"):
            verify_kernel(b"", field)
        with self.assertRaisesRegex(ValueError, "three matching"):
            check(rows[:-1])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check(rows[:-1] + [f"{name},3,8"])
        with self.assertRaisesRegex(ValueError, "mismatch"):
            check(rows[:-1] + [f"{name},3,nan"])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch")
    def test_vector_pair_requires_all_bits(self):
        import torch

        import vector_pair

        a = torch.tensor([0.0, 0.5], dtype=torch.bfloat16)
        flags = torch.tensor([True])
        b = a.clone()
        vector_pair.exact(a, flags, b, flags.clone())
        with self.assertRaises(AssertionError):
            vector_pair.exact(a, flags, a, flags)
        with self.assertRaises(AssertionError):
            vector_pair.exact(a, flags, b, ~flags)
        b[0] = -0.0
        with self.assertRaises(AssertionError):
            vector_pair.exact(a, flags, b, flags)

    def test_tile_permutations(self):
        import tile_order as t

        # Check both emitted functions as well as interpreting the scalar
        # instructions for every site and tile (including odd final groups).
        def evaluate(body, ctx, raw):
            values = {
                "%context": ctx,
                "%site": raw % 24,
                "%launch_id": raw,
                "%sites": 24,
                "%zero": 0,
            }
            for line in body.splitlines():
                if line.startswith("scf.for"):
                    continue
                key, op = line.strip().split(" = arith.")
                tokens = op.split(" : ")[0].replace(",", "").split()
                name = tokens[0]
                if name == "constant":
                    values[key] = int(tokens[1])
                    continue
                x, y = values[tokens[-2]], values[tokens[-1]]
                if name == "cmpi":
                    values[key] = {
                        "eq": x == y,
                        "slt": x < y,
                        "sge": x >= y,
                        "ne": x != y,
                    }[tokens[1]]
                elif name == "select":
                    values[key] = x if values[tokens[1]] else y
                else:
                    values[key] = {
                        "addi": x + y,
                        "subi": x - y,
                        "muli": x * y,
                        "andi": x & y,
                        "xori": x ^ y,
                        "divsi": x // (y or 1),
                        "remsi": x % (y or 1),
                    }[name]
            return values["%task"]

        for key, (_, *actions) in t.CASES.items():
            body = t.schedule(actions)
            with TemporaryDirectory() as d:
                source = Path(d) / "lower.py"
                source.write_bytes(Path(schedule.__file__).read_bytes())
                t.specialize(source, key)
                entry = runpy.run_path(str(source))["entry_body"]
                for cube in (True, False):
                    self.assertIn(body, entry(cube))
            for ctx in t.LONG:
                self.assertEqual(
                    [evaluate(body, ctx, i) for i in range(1024)],
                    [t.permutation(i, ctx, actions) for i in range(1024)],
                )
                work = t.loads(ctx, actions)
                base = t.loads(ctx, ())
                self.assertEqual(sum(work), sum(base))
                if "balance" in actions:
                    self.assertLessEqual(max(work) - min(work), 4)
                else:
                    self.assertEqual(work, base)

    def test_protected_pair_cannot_use_the_prior_float_binary(self):
        import copy

        import schedule_panel

        kv = {"rank": 0, "layer": 0, "bitwise": True, "context": 16384}
        metric = {
            "l2": 0.001,
            "sq_error": 1e-6,
            "sq_norm": 1.0,
            "rejects": 0,
            "common_fallback_exact": True,
            "matched_exact": True,
            "flag_diff": 0,
            "route_diff": 0,
            "same_v2": True,
        }
        rows = [
            kv
            | {
                "rank": r,
                "layer": i,
                "metrics": {"pv8": metric.copy(), "inner16": metric.copy()},
            }
            for r in (0, 1)
            for i in range(48)
        ]
        hashes = {"pv8": "p", "inner16": "h", "prior8": "b", "prior16": "a"}
        cfg = {
            k: k
            for k in (
                "peer_schedule",
                "names",
                "thresholds",
                "threshold_sha256",
                "threshold_source",
                "center_sha256",
                "page_source",
                "overlap",
                "wide",
                "board",
                "ranks",
                "private",
            )
        }
        cfg.update(
            standalone_context=None,
            contexts=[16384],
            advance_tiles=True,
            export=True,
            export_all=True,
            extra_panels=[],
            panel="case",
        )
        op = {"config": cfg, "sha256": hashes}
        original = op | {"records": rows, "completed": True}
        cur = copy.deepcopy(original)
        inputs = {
            "boost_16384": op,
            "orbit_real_mid_panel": original,
            "edge_panel_real_mid": cur,
        }
        result = {"edge_schedule": {"boost_16384": {"hashes": hashes, "name": "fast"}}}

        def check():
            return schedule_panel.exact_pair(inputs, result)["edge_panel_real_mid"][
                "positions"
            ]

        with (
            mock.patch("schedule_peer.validate", return_value="fast"),
            mock.patch("phase_pages.validate"),
        ):
            self.assertEqual(check(), 96)
            cur["sha256"]["inner16"] = "old"
            with self.assertRaises(AssertionError):
                check()
            cur["sha256"]["inner16"] = "h"
            cur["records"][-1]["metrics"]["inner16"]["same_v2"] = False
            with self.assertRaises(AssertionError):
                check()
            cur["records"][-1]["metrics"]["inner16"]["same_v2"] = True
            self.assertEqual(check(), 96)
            cur["records"].pop()
            with self.assertRaises(AssertionError):
                check()

    def test_schedule_panel_requires_all_graph_outputs(self):
        import copy

        import schedule_panel

        base = {
            "l2": 0.001,
            "sq_error": 1.0e-6,
            "sq_norm": 1.0,
            "rejects": 0,
            "common_fallback_exact": True,
            "matched_exact": True,
            "flag_diff": 0,
            "route_diff": 0,
        }
        rows = [
            {
                "rank": i,
                "layer": j,
                "context": 16384,
                "bitwise": True,
                "metrics": {"pv8": base.copy(), "inner16": base.copy()},
            }
            for i in (0, 1)
            for j in range(48)
        ]
        frozen = {"completed": True, "config": {"contexts": [16384]}, "records": rows}
        trial = copy.deepcopy(frozen)
        trial["config"]["panel_trial"] = "candidate"
        for r in trial["records"]:
            r["metrics"]["candidate"] = dict(base, same_orbit=True)
        observed, _ = schedule_panel.compare_calls(trial, frozen)
        self.assertEqual(len(observed), 96)
        last = trial["records"][-1]["metrics"]["candidate"]
        for k, value in (("same_orbit", False), ("route_diff", 1), ("l2", 0.002)):
            with mock.patch.dict(last, {k: value}), self.assertRaises(AssertionError):
                schedule_panel.compare_calls(trial, frozen)

    def test_strided_vmadd_covers_every_block_with_its_original_broadcast(self):
        import shutil

        import affine_issue
        import phase_pages
        import schedule_variants as q
        import vector_study

        expected = [(x, x // 512 * 16) for x in range(0, 64 * 512, 16)]
        for stride in (2, 4):
            for n in (1, 2, 4, 6, 8, 10, 12, 16, 32, 64):
                for column in (False, True):
                    actual = sorted(
                        (q.offset(x, stride) + (i * step + b * stride) * 16, c + i * 16)
                        for x, c, rows, step in affine_issue.calls(n, column, False)
                        for i in range(rows)
                        for b in range(8)
                    )
                    self.assertEqual(actual, expected)
        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as tmp:
            q.register()
            for case, (base, stride) in q.STRIDES.items():
                src = Path(tmp) / case
                shutil.copytree(Path(__file__).parent / "kernels", src)
                f = src / "c8_paged_int8_pv_vector.cce"
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, case)
                q.specialize(src, case)
                n = affine_issue.BATCHES[base][0]
                lines = [l for l in f.read_text().splitlines() if "vmadd(" in l]
                self.assertEqual(len(lines), 4 * math.ceil(64 / n))
                self.assertTrue(
                    all(l.endswith(f", {stride}, 0, 0, 32, 1, 1);") for l in lines)
                )

            cfg = {"standalone_context": 32768, "vector_study": list(q.STRIDES)}
            cfg["affine_stride"] = q.definitions(cfg)
            q.verify(cfg)
            cfg["affine_stride"]["source"] = "changed"
            with self.assertRaises(AssertionError):
                q.verify(cfg)
            cfg["affine_stride"] = q.definitions(cfg)
            cfg["affine_stride"]["plans"]["stride4_8"][1] = 1
            with self.assertRaises(AssertionError):
                q.verify(cfg)

    def test_fp32_merge_buffers_stay_disjoint_and_expand_after_last_merge(self):
        import shutil

        import phase_pages
        import schedule_peer
        import schedule_variants as q
        import vector_study

        for bad in ((256, -1), (32, 64), (512, 256), (8, 0), (64, 8)):
            with self.assertRaises(AssertionError):
                q._displacements(*bad)
        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as tmp:
            q.register()
            for name, (_, step, acc) in q.PLACEMENTS.items():
                first, second = q._displacements(step, acc)
                self.assertGreaterEqual(first, 0)
                self.assertLessEqual(first + 8192, second)
                self.assertLessEqual(second + 32768, 41216)
                src = Path(tmp) / name
                shutil.copytree(Path(__file__).parent / "kernels", src)
                f = src / "c8_paged_int8_pv_vector.cce"
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, name)
                q.specialize(src, name)
                code = f.read_text()
                self.assertIn("constexpr int Mass = QueryStage + 512;", code)
                self.assertIn(f"int BandStep = ValueScale + 512 + {first};", code)
                self.assertIn(f"int Numerator = ValueScale + 512 + {second};", code)
                out = code.split("_mlir_ciface_flagos_paged_pv_output(")[1]
                self.assertLess(
                    out.index("vmuls(compact, mass,"),
                    out.index("mass = scratch<float>(BandStep);"),
                )
                self.assertLess(
                    out.index("mass = scratch<float>(BandStep);"), out.index("vbrcb(")
                )
            cfg = schedule_peer.describe(list(q.PLACEMENTS), 16384)
            cfg["standalone_context"] = 16384
            q.verify(cfg)
            cfg["affine_stride"]["placements"]["place_n_ref"][1] = 192
            with self.assertRaises(AssertionError):
                q.verify(cfg)

    def test_matched_controls_use_single_candidate(self):
        from schedule_evidence import split_prefill

        def case(x, y):
            return {"prefill_s": {"left_ms": x, "candidate_ms": y}}

        row = {"frozen": case(10, 7), "inner16": case(8, 7)}
        result = split_prefill(row)
        self.assertEqual(result["combined_ms"], 3)
        self.assertEqual(result["other_changes_ms"], 2)
        self.assertAlmostEqual(result["pv_fraction"], 1 / 3)
        with self.assertRaises(AssertionError):
            split_prefill(dict(row, inner16=case(8, 6)))
        self.assertIsNone(split_prefill(dict(row, frozen=case(7, 7)))["pv_fraction"])

    def test_scheduled_coverage_uses_distinct_prompts_and_weights_by_norm(self):
        import schedule_evidence as se

        selected = {"phase": {"sha": "a"}, "phase16": {"sha": "b"}}
        data = {"trial_best_repeat": {"schedule": selected}}
        docs = {}
        studies = {
            "documents": ("doc", 1),
            "reserve_retrieval_documents": ("reserved", 1),
        }
        with mock.patch.object(se, "STUDIES", studies):
            for k, n in studies.values():
                data[k] = {
                    "schedule": selected,
                    "bit_exact_vector_calls": 240,
                    "accuracy": {
                        "prompts": n,
                        **{str(ctx): {"n": 96} for ctx in (16384, 24576, 32768)},
                    },
                }
                group = {
                    "n": 96,
                    "sq_error": 1e-4,
                    "sq_norm": 2 if k == "doc" else 8,
                    "max_l2": 0.0075,
                    "max_head": 0.009,
                    "max_row": 0.012,
                    "worst": [],
                    "worst_head": [],
                    "over": [],
                    "heads_over": 0,
                    "flag_differences": 0,
                    "fallback_tiles": 1,
                }
                docs[k] = {
                    "pv": {
                        "shadow_guard": True,
                        "outer_eight": True,
                        "vector_trial": selected,
                        "reserve_table": k == "reserved",
                    },
                    "document_checks": [
                        {
                            "input_token_sha256": k,
                            "bit_exact_vector_calls": 240,
                            "groups": dict.fromkeys(("16384", "24576", "32768"), group),
                        }
                    ],
                }
            result = {"scheduling": data}
            x = se.coverage(docs, result)
            self.assertTrue(x["covered_all_five"])
            self.assertEqual(x["bit_exact_mixed_calls"], 480)
            self.assertEqual(x["unique"]["tensors"], 576)
            self.assertAlmostEqual(x["unique"]["global_pct"], 100 * math.sqrt(2e-5))
            self.assertFalse(x["all_checked_with_new_fp16"])
            for k in ("doc", "reserved"):
                docs[k]["pv"]["peer_control"] = {"peer": "a", "peer16": "b"}
                docs[k]["document_checks"][0]["bit_exact_protected_calls"] = 48
                data[k]["bit_exact_protected_calls"] = 48
            y = se.coverage(docs, result)
            self.assertTrue(y["all_checked_with_new_fp16"])
            self.assertEqual(y["extra_bit_exact_protected_calls"], 96)
            rec = docs["reserved"]["document_checks"][0]
            for changes in (
                {"input_token_sha256": "doc"},
                {"bit_exact_vector_calls": 239},
            ):
                with mock.patch.dict(rec, changes), self.assertRaises(AssertionError):
                    se.coverage(docs, result)
            for changes in (
                {"candidate_states": True},
                {"reserve_table": False},
                {"vector_trial": {}},
            ):
                with (
                    mock.patch.dict(docs["reserved"]["pv"], changes),
                    self.assertRaises(AssertionError),
                ):
                    se.coverage(docs, result)

    def test_row_mass_modes_leave_probability_values_and_sums_live(self):
        import shutil

        import mass_issue as m
        import phase_pages
        import schedule_peer
        import vector_study

        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as tmp:
            m.register()
            for name, (_, early, defer, split) in m.MASS_STUDY.items():
                src = Path(tmp) / name
                shutil.copytree(Path(__file__).parent / "kernels", src)
                f = src / "c8_paged_int8_pv_vector.cce"
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, name)
                m.specialize(src, name)
                s = f.read_text()
                self.assertEqual(s.count("vconv_f162f32(m32, rs,"), 1)
                a = s.index("vconv_f162f32(m32, rs,")
                b = s.index("vmla(mass, m32, factor,")
                self.assertLess(s.index("tick(10);"), a)
                self.assertEqual(a < s.index("tick(11);"), early)
                self.assertIn("pipe_barrier(PIPE_V);", s[a:b])
                self.assertEqual("vadd(m32, m32, m32" not in s, defer)
                self.assertEqual("vmuls(compact, mass, 2.f / 127.f," in s, defer)
                if split:
                    block = s[s.index("#if PV_PAIR_DEN\n") : s.index("    tick(10);")]
                    self.assertLess(
                        block.index("vmuls(a,"), block.index("vadd(x + 16384,")
                    )
                    self.assertLess(
                        block.index("vadd(x + 16384,"), block.rindex("vcadd(rs,")
                    )
            cfg = schedule_peer.describe(list(m.MASS_STUDY), 16384)
            cfg["standalone_context"] = 16384
            m.verify(cfg)
            cfg["mass_strategy"]["plans"]["denom_w_half"][2] = False
            with self.assertRaises(AssertionError):
                m.verify(cfg)

    def test_aic_reads_charge_the_zero_point_bias_on_every_inner_page(self):
        from schedule_peer import traffic

        def counts(kib):
            return {"graph": {"aic_GM_to_L1_datas(KB)": kib}}

        profile = {"inner16": counts(18481152), "pv8": counts(11365632)}
        report = traffic(profile, 32768)
        self.assertEqual(report["inner_pages_with_repeats"], 55808)
        self.assertEqual(report["bias_bytes_added"], 55808 * 512)
        self.assertEqual(report["observed_bytes_saved"], report["expected_bytes_saved"])
        profile["pv8"] = counts(11365631)
        with self.assertRaises(AssertionError):
            traffic(profile, 32768)

    def test_ordered_exponent_and_partial_merge_waves(self):
        import re
        import shutil

        import phase_pages
        import schedule_peer
        import vector_study
        import wave_study as w

        # Interpret data footprints independently of the source generator.
        def check_exponents(text):
            writes, ready, exp = set(), set(), set()
            t = text[text.index("    tick(5);") :]
            for line in t[: t.index("    } else {")].splitlines():
                match = w.VMADD.fullmatch(line)
                if match:
                    x, scale, add, stride = map(int, match.groups())
                    self.assertEqual(scale, add)
                    for i in range(8):
                        p = x + i * stride * 16
                        self.assertNotIn(p, writes)
                        self.assertNotIn(p, ready)
                        writes.add(p)
                elif "pipe_barrier(PIPE_V);" in line:
                    ready.update(writes)
                    writes.clear()
                elif "vexp(" in line:
                    pos, other, n, *_ = map(int, re.findall(r"\d+", line))
                    self.assertEqual(pos, other)
                    for p in range(pos, pos + 128 * n, 128):
                        self.assertIn(p, ready)
                        self.assertNotIn(p, exp)
                        exp.add(p)
            self.assertEqual(exp, set(range(0, 32768, 128)))
            self.assertEqual(ready, exp)
            self.assertEqual(len(writes), 0)

        def check_merge(text):
            calls = text[text.index("auto *part32 = scratch<float>(Merge)") :].split(
                "#ifdef PV8_OVERLAP"
            )[0]
            blocks = []
            for line in calls.splitlines():
                if "vmla(acc + " not in line:
                    continue
                args = line.split("vmla(")[1].split(");")[0].split(", ")
                start = int(args[0].split(" + ")[1])
                count, bd, bs, bt, rd, rs, rt = map(int, args[3:])
                sources = {}
                for src, blk, rep in ((args[1], bs, rs), (args[2], bt, rt)):
                    ptr, idx = src.split(" + ")
                    sources[ptr] = (int(idx), blk, rep)
                for r in range(count):
                    for lane in range(8):
                        dest = start + 8 * (lane * bd + r * rd)
                        blocks.append(dest)
                        for name, expected in (
                            ("part32", dest),
                            ("pc", dest // 128 * 8),
                        ):
                            base, blk, rep = sources[name]
                            self.assertEqual(
                                base + 8 * (blk * lane + rep * r), expected
                            )
            self.assertEqual(sorted(blocks), list(range(0, 8192, 8)))

        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as tmp:
            w.register()
            for name, (_base, spans, *_) in w.PLANS.items():
                src = Path(tmp) / name
                shutil.copytree(Path(__file__).parent / "kernels", src)
                f = src / w.KERNEL
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, name)
                w.specialize(src, name)
                text = f.read_text()
                self.assertEqual(text.count("{"), text.count("}"))
                if spans:
                    check_exponents(text)
                else:
                    check_merge(text)
                ctx = 16384 if name.endswith("wide") else 32768
                cfg = schedule_peer.describe([name], ctx) | {"standalone_context": ctx}
                w.verify(cfg)
                cfg["waves"]["source"] = "incorrect"
                with self.assertRaises(AssertionError):
                    w.verify(cfg)

    def test_earlier_edge_dma_changes_no_math_or_copy_shape(self):
        import re
        import shutil

        import edge_study as e
        import phase_pages
        import schedule_peer
        import vector_study

        def trial(name):
            folder = Path(tmp) / name
            if not folder.exists():
                shutil.copytree(Path(__file__).parent / "kernels", folder)
                f = folder / e.KERNEL
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, name)
                e.specialize(folder, name)
            return (folder / e.KERNEL).read_text()

        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as tmp:
            e.register()
            for name, (base, preload, early) in e.PLANS.items():
                d = trial(name)
                orig = trial(base)
                # All math instructions and the DMA descriptors stay identical.
                maths = r"^\s*(v[a-z0-9_]+\(.+\);)"
                copies = r"^\s*(copy_\w+\(.+)"
                self.assertEqual(
                    re.findall(maths, d, re.MULTILINE),
                    re.findall(maths, orig, re.MULTILINE),
                )
                self.assertCountEqual(
                    re.findall(copies, d, re.MULTILINE),
                    re.findall(copies, orig, re.MULTILINE),
                )
                pos = d.index("copy_gm_to_ubuf(mask,")
                use = d.index("vmin(", d.index("    tick(2);"))
                self.assertEqual(pos < d.index("    tick(2);"), preload)
                self.assertLess(d.index("vconv_s82f16(x + 16384,"), pos)
                self.assertLess(
                    pos, d.index("wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);")
                )
                self.assertLess(
                    d.index("wait_flag(PIPE_MTE2, PIPE_V, EVENT_ID6);"), use
                )
                store = d.index("copy_ubuf_to_gm(dst +")
                self.assertLess(d.index("vexp(x + 16384,"), store)
                self.assertEqual(store < d.index("    tick(7);"), early)
                self.assertLess(
                    store, d.index("wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);")
                )
                self.assertLess(
                    d.index("wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);"),
                    d.index("void _mlir_ciface_flagos_paged_pv_probability"),
                )
                if early:
                    self.assertIn("if (!edge) {\n        vconv_f162s8f", d)
                    self.assertIn(
                        "if (edge)\n        wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID6);", d
                    )
                ctx = 16384 if name.endswith("wide") else 32768
                cfg = schedule_peer.describe([base, name], ctx) | {
                    "standalone_context": ctx
                }
                e.verify(cfg)
                cfg["edge_dma"]["plans"][name][1] = not preload
                with self.assertRaises(AssertionError):
                    e.verify(cfg)

    def test_causal_mask_range_while_prefetching(self):
        # 64 queries × 2 heads per Cube tile. Each AIV holds 32
        # query pairs. Every last-band mask has a disjoint 32 KiB slice.
        for ctx in (16384, 24576, 32768):
            for start in range(ctx - 8192, ctx, 64):
                last = (start + 64 - 1) // 512
                self.assertEqual(last, start // 512)
                self.assertEqual((start // 512 - last) & 1, 0)
                for sub in (0, 1):
                    row = (start + 32 * sub) % 512
                    self.assertLessEqual(row + 32, 512)
                    self.assertEqual(32 * 512 * 2, 32768)

    def test_boundary_timing_requires_a_real_anchor_and_preserves_pairs(self):
        import schedule_evidence as s

        run = {
            "config": {
                "vector_study": ["start", "move", "other"],
                "layer_order": 2,
                "edge_dma": {"plans": {"move": ["start", True, True]}},
                "carry_tasks": {"plans": {"other": ["untimed", True]}},
            },
            "ranks": {
                "1": {
                    "times": {"start": [3.0, 4.0], "move": [4.0, 3.5]},
                    "ready": {"start": [2.0, 2.0], "move": [1.6, 1.6]},
                    "layer_order": {
                        "sequence_ms": {
                            "guard_start": [384.0, 432.0],
                            "guard_move": [336.0, 336.0],
                            "cann": [96.0, 96.0],
                        }
                    },
                },
            },
        }
        ans = s.task_boundaries(run)
        self.assertEqual(ans["anchor"], {"move": "start"})
        paired = ans["paired_ms"]["1"]["move"]
        self.assertEqual(paired["ordered"]["delta"], 1.5)
        self.assertEqual(paired["times"]["negative"], 1)
        self.assertAlmostEqual(paired["ready"]["speedup"], 1.25)
        run["ranks"]["1"]["times"]["move"].pop()
        with self.assertRaises(AssertionError):
            s.task_boundaries(run)
        run["config"]["vector_study"].remove("start")
        self.assertIsNone(s.task_boundaries(run))

    def test_join_handoffs_at_every_site(self):
        import tile_order

        # Each FIFO has one outstanding item per physical slot. Check both
        # producer-first and consumer-first execution, including the last
        # drain. The vector side must observe all logical pages in order.
        def producer(work):
            for i, count in enumerate(work):
                if i:
                    for b in range(work[i - 1] - 3, work[i - 1]):
                        yield False, "p", i - 1, b
                        yield True, "result", i - 1, b
                        yield True, "qk", i, b % 3
                    yield False, "release", i - 1, 0
                else:
                    for b in range(3):
                        yield True, "qk", i, b
                for b in range(3, count):
                    yield False, "p", i, b - 3
                    yield True, "qk", i, b
            for b in range(count - 3, count):
                yield False, "p", i, b
                yield True, "result", i, b
            yield False, "release", i, 0

        def consumer(work):
            for i, count in enumerate(work):
                for b in range(count):
                    yield False, "qk", i, b
                    yield True, "p", i, b
                yield True, "release", i, 0
                for b in range(count - 3, count):
                    yield False, "result", i, b

        for n in (16384, 24576, 32768):
            stages = []
            for slot in range(1024):
                task = tile_order.permutation(slot, n, ["balance", "heads"])
                tile = task % 512 // 4
                if task >= 512:
                    tile = 127 - tile
                stages.append((n - 8192) // 512 + tile // 8 + 1)
            for site in range(24):
                for left, right in [(producer, consumer), (consumer, producer)]:
                    queue = [
                        list(reversed(list(stream(stages[site::24]))))
                        for stream in (left, right)
                    ]
                    active = {}
                    while any(queue):
                        progress = False
                        for stream in queue:
                            while stream:
                                send, channel, task, b = stream[-1]
                                here = (channel, b % 3)
                                if send:
                                    self.assertNotIn(here, active)
                                    active[here] = (task, b)
                                elif here in active:
                                    self.assertEqual(active.pop(here), (task, b))
                                else:
                                    break
                                stream.pop()
                                progress = True
                        self.assertTrue(progress)
                    self.assertFalse(active)

    def test_cross_task_carry_keeps_the_vector_program(self):
        import shutil

        import carry_study as c
        import phase_pages
        import schedule_peer
        import vector_study

        def lower(name):
            dest = Path(tmp) / name
            shutil.copytree(Path(__file__).parent / "kernels", dest)
            f = dest / "c8_paged_int8_pv_vector.cce"
            phase_pages.specialize(f, "orbit")
            vector_study.specialize(f, name)
            c.specialize(dest, name)
            p = dest / c.LOWER
            p.write_text(p.read_text().replace("ADVANCE = False", "ADVANCE = True"))
            harness = runpy.run_path(str(p))
            return (
                harness["entry_body"](True),
                harness["entry_body"](False),
                (dest / c.KERNEL).read_text(),
                f.read_text(),
            )

        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as tmp:
            c.register()
            controls = {}
            for plan, (base, fused) in c.PLANS.items():
                if base not in controls:
                    controls[base] = lower(base)
                a, v, bridge, src = lower(plan)
                original = controls[base]
                self.assertEqual(v, original[1])
                self.assertEqual(src, original[3])
                self.assertIn("%old_launch_id = arith.subi %launch_id, %sites", a)
                self.assertIn("%old_kvhead =", a)
                self.assertEqual(
                    a.count("func.call @flagos_paged_pv_carry("), int(fused)
                )
                self.assertEqual(a.count("flag = %event_12"), 2)
                self.assertTrue(bridge.startswith(original[2]))
                if fused:
                    self.assertIn("(band * 2 + next_kvhead)", bridge)
                    self.assertIn("prev % 3", bridge)
                ctx = 16384 if plan.endswith("wide") else 32768
                cfg = schedule_peer.describe([plan], ctx) | {"standalone_context": ctx}
                c.verify(cfg)
                cfg["carry_tasks"]["plans"][plan][1] = not fused
                with self.assertRaises(AssertionError):
                    c.verify(cfg)

    def test_affine_issue_covers_rows_and_exact_column_phases(self):
        import shutil

        import affine_issue as q
        import phase_pages
        import vector_study

        for stripe in (False, True):
            expected = sorted(
                (r * 128 + col * 8192 if stripe else r * 512 + 128 * col, r * 16)
                for r in range(64)
                for col in range(4)
            )
            for n in (1, 2, 4, 6, 8, 10, 12, 16, 32, 64):
                for column in (False, True):
                    actual = sorted(
                        (x + i * step * 16, c + i * 16)
                        for x, c, rows, step in q.calls(n, column, stripe)
                        for i in range(rows)
                    )
                    self.assertEqual(actual, expected)
        with (
            mock.patch.dict(vector_study.CASES),
            mock.patch.dict(q.BATCHES, {"batch_test": (6, True, "mix_both")}),
            TemporaryDirectory() as tmp,
        ):
            q.register()
            for case, (n, _, _) in q.BATCHES.items():
                src = Path(tmp) / case
                shutil.copytree(Path(__file__).parent / "kernels", src)
                f = src / "c8_paged_int8_pv_vector.cce"
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, case)
                q.specialize(src, case)
                self.assertEqual(f.read_text().count("vmadd("), 4 * math.ceil(64 / n))
            cfg = {"standalone_context": 32768, "vector_study": list(q.BATCHES)}
            cfg["affine_issue"] = q.definitions(cfg)
            q.verify(cfg)
            cfg["affine_issue"]["plans"]["batch_test"][0] = 0
            with self.assertRaises(AssertionError):
                q.verify(cfg)

    def test_independent_table_uses_only_the_staged_generator(self):
        import recall

        code = Path(recall.__file__).read_bytes()
        with TemporaryDirectory() as tmp:
            dst = Path(tmp)
            longbench.deploy(dst, None, reserve=True)
            fresh = runpy.run_path(str(dst / "recall.py"))
            self.assertEqual(fresh["SEED"], recall.RESERVE)
            self.assertGreater(abs(fresh["SEED"] - recall.SEED), recall.REQUESTS)
            with self.assertRaises(AssertionError):
                longbench.deploy(dst, dst, reserve=True)
            longbench.deploy(dst, None)
            self.assertEqual((dst / "recall.py").read_bytes(), code)
            self.assertEqual(recall.SEED, recall.PRIMARY)
            self.assertEqual(Path(recall.__file__).read_bytes(), code)

    def test_retrieval_pairs_compare_target_positions_and_keep_unparsed_cases(self):
        from copy import deepcopy

        from recall_audit import paired_changes

        hit = [True, False] * 4
        p = {
            "positions": list(range(8)),
            "table_seed": 1,
            "gold": list(range(8)),
            "ordered": hit,
            "correct": 4,
            "predicted": ["100000"],
            "output_token_sha256": "p",
        }
        q = {**p, "ordered": hit[::-1], "output_token_sha256": "q"}
        miss = dict(
            p,
            ordered=[False] * 8,
            correct=0,
            predicted=[],
            output_token_sha256="miss",
        )
        rows = [
            {"case": i, "input_token_sha256": str(i), "a": p, "b": target}
            for i, target in enumerate((p, q, miss))
        ]
        summary = paired_changes(rows, rows, "a", "b")
        self.assertEqual(summary["net_one_parsed"], 4)
        self.assertEqual(summary["net_both_parsed"], 0)
        self.assertEqual(summary["net_targets"], 4)
        self.assertEqual(summary["different_tokens"], 2)
        self.assertEqual(summary["different_score"], 1)
        self.assertEqual(summary["different_parse"], 1)
        self.assertEqual(summary["different_targets"], 12)
        other = deepcopy(rows)
        other[0]["input_token_sha256"] = "other"
        with self.assertRaises(AssertionError):
            paired_changes(rows, other, "a", "b")
        other = deepcopy(rows)
        other[1]["b"]["output_token_sha256"] = "p"
        with self.assertRaises(AssertionError):
            paired_changes(rows, other, "a", "b")
        with self.assertRaises(AssertionError):
            paired_changes(rows, rows[:2], "a", "b")

    def test_retrieval_diagnostics_keep_the_numeric_contract(self):
        import random

        import recall
        import recall_audit

        ids = [0] * 128
        rows = list(range(8))
        gold = [
            str(n)
            for n in random.Random(81934062).sample(range(100000, 1000000), 3000)[:8]
        ]

        def score(text):
            tok = SimpleNamespace(eos_token_id=1, decode=lambda tokens, **kwargs: text)
            return recall.score(tok, ids, gold, rows)

        for text, pattern, n in (
            (",".join(f"{i:04d}" for i in rows), "keys", 0),
            ("abcd", "no_digit", 0),
            ("1" + "1" * 6, "other", 0),
            (",".join(gold), "parsed", 8),
        ):
            item = score(text)
            self.assertEqual(recall_audit.kind(0, item), pattern)
            self.assertEqual(item["correct"], n)
        item["predicted"] = []
        with self.assertRaises(AssertionError):
            recall_audit.kind(0, item)

    def test_striped_score_to_probability_roundtrip(self):
        import stripe_layout as st

        # Cube outputs four independent 128x128 tiles. AIV sub-cores
        # interleave in GM, but each holds four contiguous UB stripes.
        gm = list(range(128 * 512))
        back = [None] * len(gm)
        for sub in (0, 1):
            half = [
                gm[16384 * col + 8192 * sub + k]
                for col in range(4)
                for k in range(8192)
            ]
            for row in range(64):
                for key in range(512):
                    lane = key % 128
                    ub = (key // 128) * 8192 + row * 128 + lane
                    origin = (key // 128) * 16384 + (sub * 64 + row) * 128 + lane
                    self.assertEqual(half[ub], origin)
                    self.assertEqual(ub % 128, key % 128)
                    back[origin] = half[ub]
            mask = [
                (i % 4) * 8192 + (i // 4) * 128 + j * 256
                for i in range(8)
                for j in range(32)
            ]
            self.assertEqual(sorted(mask), list(range(0, 32768, 128)))
            self.assertTrue(
                all((z % 8192) // 256 == i % 32 for i, z in enumerate(mask))
            )
        self.assertEqual(back, gm)
        for name, (score, prob, separate) in st.PLANS.items():
            st.validate(name, 32768)
            if not score:
                with self.assertRaises(ValueError):
                    st.validate(name, 16384)
            else:
                st.validate(name, 16384)
        with self.assertRaises(AssertionError):
            st.vector("missing original instructions", "stripe")

    def test_combined_probes_record_exact_edits(self):
        import shutil

        import phase_pages
        import schedule_mix as mix
        import vector_study

        root = Path(__file__).parent / "kernels"
        cases = {
            "mix_example": ("balance3", "a64", "co128", "mergecols", "denpipe", "pipe2")
        }
        with (
            mock.patch.dict(mix.CASES, cases),
            mock.patch.dict(vector_study.CASES),
            TemporaryDirectory() as d,
        ):
            registry = mix.register()
            self.assertEqual(registry["mix_example"], registry["fast3"])
            for name in mix.CASES:
                source = Path(d) / name
                shutil.copytree(root, source)
                f = source / mix.page_pipeline.VECTOR
                phase_pages.specialize(f, "orbit")
                vector_study.specialize(f, name)
                before = f.read_text()
                mix.specialize(source, name)
                self.assertTrue(
                    any(
                        (
                            (source / k).read_text()
                            != (before if k == f.name else (root / k).read_text())
                        )
                        for k in (
                            f.name,
                            mix.page_pipeline.CUBE,
                            mix.page_pipeline.LOWER,
                        )
                    )
                )
                if name == "mix_example":
                    self.assertIn("band - 2", f.read_text())
                    self.assertIn("PvHalf + 64", f.read_text())
                    self.assertIn("16, 16, 1);", f.read_text())
                    self.assertIn(
                        "%launch_id", (source / mix.page_pipeline.LOWER).read_text()
                    )
            cfg = {"vector_study": list(mix.CASES), "standalone_context": 32768}
            cfg["schedule_mix"] = mix.definitions(cfg)
            mix.verify(cfg)
            cfg["schedule_mix"]["cases"]["mix_example"]["lanes"] = []
            with self.assertRaises(AssertionError):
                mix.verify(cfg)
            with self.assertRaises(ValueError):
                mix.classify(("merge64b",), 16384)
            for bad in (
                ("den_fold", "denfirst"),
                ("balance3", "heads3"),
                ("ring2", "drainc"),
                ("z",),
            ):
                with self.assertRaises(AssertionError):
                    mix.classify(bad, 32768)

    def test_joint_pipeline_depth(self):
        import shutil

        import page_pipeline as ring
        import phase_pages
        import vector_study

        root = Path(__file__).parent / "kernels"
        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as d:
            ring.register()
            names = list(ring.CASES)
            cfg = {"standalone_context": 16384, "vector_study": names}
            cfg["page_pipeline"] = ring.definitions(cfg)
            ring.verify(cfg)
            cfg["page_pipeline"]["switches"]["pipe2"].remove("two")
            with self.assertRaises(AssertionError):
                ring.verify(cfg)
            for name, switches in ring.CASES.items():
                source = Path(d) / name
                shutil.copytree(root, source)
                phase_pages.specialize(source / ring.VECTOR, "orbit")
                vector_study.specialize(source / ring.VECTOR, name)
                ring.specialize(source, name)
                namespace = runpy.run_path(str(source / ring.LOWER))
                fn = namespace["per_tile"]
                fn.__globals__["ADVANCE"] = True
                aic, aiv = fn(True), fn(False)
                depth = 2 if "two" in switches else 3
                self.assertEqual(
                    aic.count("func.call @flagos_paged_pv_product("), depth
                )
                self.assertEqual(aiv.count("func.call @flagos_paged_pv_add("), depth)
                self.assertEqual(aic.count("func.call @flagos_paged_pv_mix("), 1)
                self.assertIn(f"sgt, %band, %{'one' if depth == 2 else 'two'}", aic)
                self.assertEqual(aic.count("flag = %event_12"), 1)
                self.assertEqual(aiv.count("flag = %event_12"), 1)
                self.assertLess(aiv.index("flag = %event_12"), aiv.index("%tail ="))
                self.assertEqual("flag = %event_13" in aic, depth == 3)
                self.assertEqual("flag = %event_13" in aiv, depth == 3)
                header = (source / ring.LAYOUT).read_text()
                cube = (source / ring.CUBE).read_text()
                vec = (source / ring.VECTOR).read_text()
                self.assertIn(f"core * 3 + band % {depth}", header)
                self.assertIn(f"const int prev = band - {depth};", cube)
                self.assertIn(f"bool first = band == {depth} + PV_FIRST;", cube)
                self.assertIn(f"if (band > {depth})", vec)
                self.assertIn(f"((band - {depth}) % 4) * VectorRows", vec)
                self.assertEqual("(band % 3) * Bytes" in vec, "v" in switches)
                if "c" in switches:
                    self.assertIn(f"(band + {depth - 1}) * BandKeys >= visible", cube)
        # Cover every causal edge, including all eight possible partially
        # visible stripe counts in a final 512-key page.
        for depth in (2, 3):
            for visible in range(8192 + 64, 32768 + 1, 64):
                n = (visible + 511) // 512
                drain = range(n - depth, n)
                self.assertEqual(
                    [b for b in drain if (b + depth - 1) * 512 >= visible],
                    list(drain)[1:],
                )
                self.assertEqual(len({b % 3 for b in drain}), depth)
                self.assertEqual(list(range(n - depth)) + list(drain), list(range(n)))
                self.assertTrue(all((b + depth) % 4 != b % 4 for b in range(n - depth)))

    def test_issue_specialization(self):
        import phase_pages
        import vector_issue as issue
        import vector_study

        source = Path(__file__).parent / "kernels" / "c8_paged_int8_pv_vector.cce"
        with mock.patch.dict(vector_study.CASES), TemporaryDirectory() as d:
            issue.register()
            x = Path(d) / source.name
            seen = set()
            for k in issue.CASES:
                x.write_bytes(source.read_bytes())
                phase_pages.specialize(x, "orbit")
                vector_study.specialize(x, k)
                old = x.read_text()
                issue.specialize(x, k)
                body = x.read_text()
                self.assertNotEqual(body, old)
                self.assertIn("    vexp(factor, factor,", body)
                self.assertIn("    vmla(mass, m32, factor,", body)
                self.assertIn("((band * 5) & 15)", body)
                self.assertIn("    tick(10);", body)
                self.assertEqual(body.count("EVENT_ID4"), old.count("EVENT_ID4"))
                for builtin in ("set_flag(", "wait_flag("):
                    self.assertEqual(body.count(builtin), old.count(builtin))
                self.assertNotIn(body, seen)
                seen.add(body)
                if k == "movepart":
                    self.assertLess(
                        body.index("prev + sub * Channels"),
                        body.index("storage + sub * VectorRows * Keys"),
                    )
                if k in ("densplit", "denpipe", "denfirst"):
                    self.assertIn("        vcadd(rs, a, 64, 1, 1, 8, 0);\n", body)
                    self.assertEqual(body.count("1 - PV_BROADCAST"), 4)
            cfg = {"vector_study": list(issue.CASES), "standalone_context": 32768}
            cfg["vector_issue"] = issue.definitions(cfg)
            issue.verify(cfg)
            cfg["vector_issue"]["switches"]["denpipe"] = []
            with self.assertRaises(AssertionError):
                issue.verify(cfg)
            cfg["standalone_context"] = 16384
            with self.assertRaises(ValueError):
                issue.definitions(cfg)

    def test_vector_lane_generation(self):
        import phase_pages
        import vector_lanes
        import vector_study

        # The first screen has its own closed set of variants.
        registry = mock.patch.dict(vector_study.CASES)
        registry.start()
        self.addCleanup(registry.stop)
        vector_lanes.register()
        source = Path(__file__).parent / "kernels" / "c8_paged_int8_pv_vector.cce"
        names = list(vector_lanes.CASES)
        seen = set()
        with TemporaryDirectory() as d:
            x = Path(d) / source.name
            for name in names:
                x.write_bytes(source.read_bytes())
                phase_pages.specialize(x, "orbit")
                vector_study.specialize(x, name)
                vector_lanes.specialize(x, name)
                variant = x.read_text()
                self.assertEqual(variant.count("vconv_f162s8f("), 2)
                self.assertIn("((band * 5) & 15)", variant)
                self.assertIn("static_assert(Partial + 16384 <= 192 * 1024)", variant)
                self.assertNotIn(variant, seen)
                seen.add(variant)
        cfg = {"lane_sweep": vector_lanes.definitions(names), "vector_study": names}
        vector_lanes.verify(cfg)
        cfg["lane_sweep"]["edits"][names[0]] = []
        with self.assertRaises(AssertionError):
            vector_lanes.verify(cfg)

    def test_sequence_speedup_uses_protected_replays(self):
        import schedule_evidence

        rank = {
            "layer_order": {
                "sequence_ms": {
                    k: [48 * t, 48 * t]
                    for k, t in {
                        "s8": 10.0,
                        "cann": 12.0,
                        "inner16": 9.0,
                        "guard": 8.5,
                        "guard_fast3": 8.0,
                        "pv8": 6.0,
                    }.items()
                }
            },
            "times": {"fast3": [7.0, 7.0], "peak_cross": [6.0, 6.0]},
            "ready": {"fast3": [6.0, 6.0], "peak_cross": [5.0, 5.0]},
        }
        rpt = {
            "config": {"mid": False, "vector_study": ["fast3", "peak_cross"]},
            "ranks": {"0": rank},
        }
        panel = schedule_evidence.complete(rpt)["0"]["guard_fast3"]
        self.assertEqual(panel["s8"]["speedup"], 1.25)
        self.assertEqual(panel["guard"]["delta"], 0.5)
        self.assertEqual(panel["cann"]["speedup"], 1.5)
        self.assertNotIn("pv8", panel)
        paired = schedule_evidence.screen(rpt)["0"]["peak_cross"]
        self.assertEqual(paired["times"]["delta"], 1.0)
        self.assertEqual(paired["ready"]["speedup"], 1.2)

    def test_trial_requires_protected_scoring(self):
        cfg = {
            "outer_eight": True,
            "float_layers": [0, 1, *range(42, 48)],
            "thresholds": "orbit",
            "sha": "old",
            "mid_sha": "old16",
            "inner_sha": "fp",
            "inner_mid_sha": "fp16",
            "vector_trial": {"phase": {"sha": "new"}, "phase16": {"sha": "new16"}},
        }
        self.assertEqual(
            audit.trial_arms([{"pv": cfg}]), ["frozen", "inner16", "trial", "guard"]
        )
        audit.check_protection(
            {"floating_calls": [24, 24]}, "trial", cfg["float_layers"], False
        )
        with self.assertRaises(AssertionError):
            audit.check_protection(
                {"floating_calls": [0, 0]}, "trial", cfg["float_layers"], False
            )
        with self.assertRaises(AssertionError):
            audit.trial_arms([{"pv": cfg}, {"pv": {}}])
        cfg["vector_trial"]["phase16"]["sha"] = "old16"
        with self.assertRaises(AssertionError):
            audit.trial_arms([{"pv": cfg}])

    def test_vector_pair_hits(self):
        import vector_pair

        cfg = {
            "float_layers": [0, 1, *range(42, 48)],
            "outer_eight": True,
            "thresholds": "orbit",
            "inner_mid_sha": "half16",
            "inner_sha": "half",
            "mid_sha": "mid",
            "sha": "tail",
            "vector_trial": {"phase": {"sha": "A"}, "phase16": {"sha": "B"}},
        }
        v = vector_pair.expected
        self.assertEqual(v(cfg, "trial", 42, 16384), "half16")
        self.assertEqual(v(cfg, "guard", 42, 24576), "half")
        self.assertEqual(v(cfg, "trial", 2, 16384), "B")
        self.assertEqual(v(cfg, "trial", 40, 32768), "A")
        self.assertEqual(v(cfg, "guard", 40, 32768), "tail")
        self.assertEqual(v(cfg, "shadow", 42, 32768), "tail")
        workers = []
        for rank in (0, 1):
            checks = []
            for i in range(48):
                for ctx in [16384, 24576, 32768]:
                    row = {"layer": i, "context": ctx}
                    if 2 <= i <= 41:
                        row["vector_equal"] = "B" if ctx == 16384 else "A"
                    checks.append(row)
            workers.append({"rank": rank, "checks": checks})
        self.assertEqual(vector_pair.check_pair(cfg, workers), 240)
        extra = dict(cfg, peer_control={"peer": "fp", "peer16": "fp_wide"})
        with self.assertRaises(AssertionError):
            vector_pair.check_pair(extra, workers)
        for worker in workers:
            for row in worker["checks"]:
                if row["layer"] in cfg["float_layers"]:
                    row["peer_equal"] = "fp_wide" if row["context"] == 16384 else "fp"
        self.assertEqual(vector_pair.check_pair(extra, workers), 240)
        checks[0]["peer_equal"] = "fp"
        with self.assertRaises(AssertionError):
            vector_pair.check_pair(extra, workers)
        for worker in workers:
            for row in worker["checks"]:
                row.pop("peer_equal", None)
        checks[8]["vector_equal"] = "wrong"
        with self.assertRaises(AssertionError):
            vector_pair.check_pair(cfg, workers)
        checks[8] = checks[7]
        with self.assertRaises(AssertionError):
            vector_pair.check_pair(cfg, workers)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch")
    def test_on_policy_copy(self):
        import torch

        result = torch.zeros((3, 2, 5), dtype=torch.bfloat16)[:, 0]
        test = torch.arange(15).reshape(3, 5).bfloat16()
        check = {}
        document_proof.propagate(result, test, check, "mixed")
        self.assertTrue(torch.equal(result, test))
        self.assertEqual(check["propagated_sha"], "mixed")
        with self.assertRaises(AssertionError):
            document_proof.propagate(result, result, {}, "wrong")

    def test_abort_needs_matching_failure_and_no_postcheck_run(self):
        raw = (
            b"FLAGOS_E2E_REQUEST c8_combined pv-inner16-audit\r\n"
            b"(Worker) PV_GATE_CHECK 1 47 0.002 0.0 0.012 0.0 0.0\n"
            b"AssertionError: (1, 47, 0.012)\n"
        )
        parsed, canon = evidence.gate_abort(raw)
        self.assertEqual(parsed["violations"][0]["fixpipe_pct"], 1.2)
        self.assertIn(b"0.012", canon)
        trial = raw.replace(b"pv-inner16-audit", b"pv-trial-audit")
        trial = trial.replace(b"0.002 0.0 0.012", b"0.011 0.0 0.009")
        trial = trial.replace(b"(1, 47, 0.012)", b"(47, 0.011, 0.0)")
        detail, _ = evidence.gate_abort(trial)
        self.assertEqual(detail["last_request"], "pv-trial-audit")
        self.assertAlmostEqual(detail["violations"][0]["old_pct"], 1.1)
        self.assertAlmostEqual(detail["violations"][0]["fixpipe_pct"], 0.9)
        with self.assertRaises(AssertionError):
            evidence.gate_abort(raw.replace(b"(1, 47", b"(0, 47"))
        with self.assertRaises(AssertionError):
            evidence.gate_abort(raw + b"FLAGOS_E2E_REQUEST c8_combined pv-frozen-1\n")

    def test_layout_comparison_is_bound_to_v3(self):
        ref = {
            "config": {"center_sha256": "f", "board": 3},
            "sha256": {"pv8": "v3", "s8": "standard"},
            "ranks": {"0": {"sha256": "r0"}, "1": {"sha256": "r1"}},
        }
        samples = {"pv8": [8, 8, 8], "alt001": [9, 9, 9]}
        record = {
            "completed": True,
            "config": {
                **ref["config"],
                "guard_test": True,
                "standalone_context": 32768,
                "names": ["pv8", "alt001"],
                "rounds": 3,
                "tune": ["000", "001"],
            },
            "sha256": dict(ref["sha256"], alt001="changed"),
            "ranks": {},
        }
        for key, rank in ref["ranks"].items():
            data = {
                **rank,
                "times": samples,
                "ready": samples,
                "stats": {
                    "pv8": {"repeat": True},
                    "alt001": {"l2": 0.003, "same_v3": True, "repeat": True},
                },
            }
            for name in ("normal", "boundary", "stress"):
                data[name] = {
                    "pv8": {"rejects": 0},
                    "alt001": {
                        "rejection_exact": True,
                        "flag_diff": 0,
                        "error": {"l2": 0.003},
                        "rejects": 0,
                    },
                }
            record["ranks"][key] = data
        measured = evidence.isolated_vector_trial(record, ref)
        self.assertEqual(measured["0"]["alt001"]["times"]["delta"], -1)
        record["ranks"]["1"]["stats"]["alt001"]["same_v3"] = False
        with self.assertRaises(AssertionError):
            evidence.isolated_vector_trial(record, ref)
        record["ranks"]["1"]["stats"]["alt001"]["same_v3"] = True
        record["sha256"]["pv8"] = "mismatch"
        with self.assertRaises(AssertionError):
            evidence.isolated_vector_trial(record, ref)

    def test_format_probe_never_supplies_a_label(self):
        import bf16_recall
        import choice_probe as cp

        entry = {
            "prefix": cp.START,
            "injected": [5, 5],
            "scores": [1, 2, -1, -2],
            "logsum": 3,
            "top": 33,
            "sampled": 33,
        }
        a = cp.measure(entry, "A")
        b = cp.measure(entry, "B")
        self.assertEqual(a["pick"], "B")
        self.assertEqual(b["pick"], "B")
        self.assertEqual(a["hit"], 0)
        self.assertEqual(b["hit"], 1)
        self.assertAlmostEqual(a["nll"] - b["nll"], 1)
        self.assertAlmostEqual(sum(a["p"]), 1)
        self.assertEqual(a["p"], b["p"])
        with self.assertRaises(AssertionError):
            cp.measure({**entry, "injected": [5, 6]}, "B")
        script = cp.bf_phase(bf16_recall.CONTROL_CODE)
        self.assertNotIn("Natural greedy BF16 control", script)
        self.assertIn("choice_probe.start(engine,tok)", script)
        self.assertIn("choice_probe.finish(engine,generated)", script)
        compile("def runner():\n" + script, "<choice>", "exec")

    def test_segment_diagnostic(self):
        import guard_policy as gp
        import segment_probe as p

        worker = {
            "marks": list(p.MARKS),
            "layer_ms": [[1.0] * 9 + [9.0] for i in range(48)],
        }
        q = p.summarize(worker, gp.OUTER_EIGHT)
        self.assertEqual(q["span"], 9 * 48)
        self.assertEqual(q["kv16"], 96)
        self.assertEqual(q["long"], 4 * 48)
        self.assertEqual(q["mixed_layers"], 4 * 40)
        self.assertEqual(q["protected_layers"], 4 * 8)
        worker["layer_ms"][5][6] = 0.01
        with self.assertRaises(AssertionError):
            p.summarize(worker, gp.OUTER_EIGHT)

    def test_budget_uses_paired_requests(self):
        import compare_speed as compare

        xs = [(i + 1) * 3 for i in range(5)]
        ys = [v / 2 for v in xs]
        for key in compare.GOALS:
            rec = compare.pair(xs, ys, key)
            self.assertEqual(rec["ci95_ratio"], [2, 2])
            self.assertEqual(rec["ratio"], 2)
            self.assertEqual(rec["faster_pairs"], 5)
            self.assertLess(rec["needed_ms"], 0)
        self.assertNotIn("needed_ms", compare.pair(ys, xs, "decode_s"))
        with self.assertRaises(AssertionError):
            compare.pair(ys, xs[1:], "prefill_s")

    def test_quick_report_separates_the_fp16_pv_control(self):
        import compare_speed as compare

        def stage(left, right):
            return {
                "left_ms": left,
                "candidate_ms": right,
                "ratio": left / right,
                "ci95_ratio": [left / right, left / right],
                "faster_pairs": 24 if left > right else 0,
                "n": 24,
            }

        r = {
            "board": 3,
            "devices": [6, 7],
            "target": "guard",
            "frozen": {k: stage(12, 10) for k in compare.STAGES},
            "inner16": {k: stage(11, 10) for k in compare.STAGES},
        }
        r["inner16"]["decode_s"] = stage(9, 10)
        output = "\n".join(compare.markdown(r))
        self.assertIn("Prefill | 12.0000 | 10.0000 | 1.2000×", output)
        self.assertIn("Prefill | 11.0000 | 10.0000 | +1.0000 | 1.1000×", output)
        self.assertIn("Decode | 9.0000 | 10.0000 | -1.0000 | 0.9000×", output)

    def test_trial_segments(self):
        import segment_probe as p
        import vector_pair as v

        cfg = {
            "observe_segments": True,
            "outer_eight": True,
            "thresholds": "orbit",
            "float_layers": [0, 1, *range(42, 48)],
            "sha": "original",
            "mid_sha": "orig16",
            "inner_sha": "parent",
            "inner_mid_sha": "parent16",
            "vector_trial": {"phase": {"sha": "a"}, "phase16": {"sha": "b"}},
        }

        def item(t):
            return {
                "prefill_s": 2.0,
                "segment_trace": [
                    {
                        "marks": list(p.MARKS),
                        "rank": r,
                        "layer_ms": [[t] * 9 + [9 * t] for _ in range(48)],
                    }
                    for r in (1, 0)
                ],
            }

        sample = {m: item(i + 1) for i, m in enumerate(v.ARMS)}
        d = {"pv": cfg, "samples": [sample] * 24}
        with mock.patch.object(audit, "paired", side_effect=lambda x, y: x[0] - y[0]):
            stats = p.report(d)
        self.assertEqual(stats["0"]["main16"]["trial_vs_guard_ms"], 48)
        self.assertEqual(stats["1"]["long"]["trial_vs_c8_ms"], -2 * 48 * 4)
        self.assertEqual(stats["0"]["mixed_layers"]["trial_vs_inner_ms"], -40 * 4)
        self.assertIn("trial", stats["1"]["kv32"]["median_ms"])
        self.assertNotIn("int8", stats["0"]["kv24"]["median_ms"])

    def test_host_observation(self):
        from host_observe import request_stats

        worker = {
            "updates": [(10, 8)] * 127,
            "starts": [(5000000 * i, 2000000 * i, i, 2 * i, 5) for i in range(127)],
            "load_after": [5, 4, 3],
        }
        summary = request_stats(worker)
        self.assertEqual(summary["scheduled_ms"], 252)
        self.assertEqual(summary["not_running_ms"], 378)
        self.assertEqual(summary["involuntary"], 252)
        worker["starts"][-1] = (*worker["starts"][-1][:4], 4)
        with self.assertRaises(AssertionError):
            request_stats(worker)

    def test_guard_policy_must_agree_with_dispatch(self):
        import guard_policy

        for k in (True, False):
            seq = list(guard_policy.select(k))
            self.assertEqual(len(seq), 8 if k else 4)
            self.assertEqual(k, 47 in seq)
            self.assertEqual(
                guard_policy.checked({"outer_eight": k, "float_layers": seq}), seq
            )
            with self.assertRaises(ValueError):
                guard_policy.checked({"outer_eight": not k, "float_layers": seq})

    def test_route_grid(self):
        import guard_policy as gp

        cfg = {
            "guard_grid": True,
            "mid_sha": "p16",
            "sha": "p",
            "inner_mid_sha": "m16",
            "inner_sha": "m",
            "frozen_mid_sha": "f",
            "baseline": "s",
        }
        for mode, nf, nh, ni in (
            ("frozen", 144, 0, 0),
            ("guard4", 0, 12, 132),
            ("guard", 0, 24, 120),
            ("keep2", 3, 24, 117),
        ):
            hashes = [
                gp.grid_hash(cfg, mode, i, j)
                for i in range(48)
                for j in (16384, 24576, 32768)
            ]
            self.assertEqual(nf, hashes.count("f") + hashes.count("s"))
            self.assertEqual(nh, hashes.count("m") + hashes.count("m16"))
            self.assertEqual(ni, hashes.count("p") + hashes.count("p16"))
            if mode == "keep2":
                self.assertEqual(hashes[6:9], ["f", "s", "s"])
                self.assertEqual(hashes[-3:], ["m16", "m", "m"])
        with self.assertRaises(ValueError):
            gp.grid_arm("other", 2)

    def test_scoring_rejects_missing_c8_calls(self):
        import guard_policy as gp

        layers = list(gp.OUTER_EIGHT)
        conf = {
            "guard_grid": True,
            "outer_eight": True,
            "float_layers": layers,
            "baseline": audit.S8,
            "frozen_mid_sha": audit.F16,
            "inner_sha": "m",
            "inner_mid_sha": "m16",
            "mid_sha": "p16",
            "sha": "p",
        }
        self.assertTrue(audit.scoring_grid([{"pv": conf}]))
        for bad in ({"guard_grid": False}, {"sha": "m"}, {"baseline": "bad"}):
            with self.assertRaises(AssertionError):
                audit.scoring_grid([{"pv": conf}, {"pv": {**conf, **bad}}])
        for mode, orig, wide in (
            ("frozen", 0, 0),
            ("guard4", 0, 12),
            ("guard", 0, 24),
            ("keep2", 3, 24),
        ):
            entry = {"frozen_calls": [orig, orig], "floating_calls": [wide, wide]}
            audit.check_protection(entry, mode, layers, True)
            for field in entry:
                with self.assertRaises(AssertionError):
                    audit.check_protection(
                        {**entry, field: [entry[field][0], -1]}, mode, layers, True
                    )

    def test_advance_checks_both_v2_binaries(self):
        ref = {
            "config": {
                "board": 3,
                "center_sha256": "reference",
                "overlap": False,
                "wide": False,
                "mid": False,
                "ranks": [0, 1],
            },
            "sha256": {"s8": "s", "pv8": "q", "inner16": "f"},
        }
        d = {
            "completed": True,
            "config": {
                **ref["config"],
                "diagnose": False,
                "advance_tiles": True,
                "names": ["pv8", "inner16", "prior8", "prior16"],
            },
            "sha256": {
                "s8": "s",
                "pv8": "q3",
                "inner16": "f3",
                "prior8": "q",
                "prior16": "f",
            },
        }
        self.assertEqual(evidence.advance_contract(d, ref), "s8")
        for name in ("prior8", "prior16", "s8"):
            wrong = dict(d, sha256={**d["sha256"], name: "other"})
            with self.assertRaises(AssertionError):
                evidence.advance_contract(wrong, ref)
        for name in ("pv8", "inner16"):
            duplicate = dict(d, sha256={**d["sha256"], name: ref["sha256"][name]})
            with self.assertRaises(AssertionError):
                evidence.advance_contract(duplicate, ref)

    def test_release_moves_without_removing_event_or_changing_cube(self):
        with mock.patch.object(schedule, "ADVANCE", False):
            previous = [schedule.per_tile(c) for c in (False, True)]
        with mock.patch.object(schedule, "ADVANCE", True):
            advanced = [schedule.per_tile(c) for c in (False, True)]
        send = schedule.synchronization("release", 12, sending=True)
        wait = schedule.synchronization("release", 12, sending=False)
        self.assertEqual(previous[1], advanced[1])
        self.assertEqual(advanced[1].count(wait), 1)
        for program in (previous[0], advanced[0]):
            self.assertEqual(program.count(send), 1)
        self.assertEqual(previous[0].replace(send, ""), advanced[0].replace(send, ""))
        self.assertLess(advanced[0].index(send), advanced[0].index("%earlier"))
        self.assertGreater(previous[0].index(send), previous[0].index("%last_band"))

    def test_causal_stripes_keep_all_live_tokens(self):
        for end in (16384, 24576, 32768):
            for visible in range(end - 8192 + 64, end + 1, 64):
                count = (visible + 511) // 512
                stripes = (visible - (count - 1) * 512 + 127) // 128
                self.assertIn(stripes, (1, 2, 3, 4))
                stop = (count - 1) * 512 + stripes * 128
                self.assertLessEqual(visible, stop)
                self.assertLess(stop - visible, 128)
                # One M->MTE1 event per reuse, one MTE1->MTE2 per buffer wrap.
                self.assertEqual(
                    sum(i + 1 < stripes for i in range(stripes)), stripes - 1
                )
                self.assertEqual((stripes > 2) + (stripes > 3), max(0, stripes - 2))

    def test_full_document_proof_rejects_incomplete_and_wrong_routes(self):
        cfg = {
            "all_documents": True,
            "shadow_guard": True,
            "no_expand": True,
            "float_layers": [0, 1, 42, 43],
            "mid_sha": "mid",
            "inner_mid_sha": "midf",
            "sha": "tail",
            "inner_sha": "tailf",
        }
        a = {
            "sq_norm": 1.0,
            "sq_error": 0.005**2,
            "l2": 0.005,
            "heads": [0.005] * 16,
            "rejects": 0,
            "flag_diff": 0,
            "rejection_exact": True,
            "max_row": 0.04,
            "cpu_l2_delta": 0.0,
        }

        def proof(rank):
            hits, checks = [], []
            for layer, c in sorted(document_proof.SITES):
                prefix = "inner_" if layer in cfg["float_layers"] else ""
                hits.append(
                    [layer, c, cfg[prefix + ("mid_sha" if c == 16384 else "sha")]]
                )
                checks.append(dict(a, layer=layer, context=c))
            return {"rank": rank, "mode": "shadow", "hits": hits, "checks": checks}

        row = {"case": 1, "graph_replays": 127, "proofs": [proof(0), proof(1)]}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "out.json"
            result = document_proof.store(path, row, cfg)
            self.assertEqual(result["groups"]["16384"]["n"], 96)
            self.assertTrue((path.parent / "document-evidence" / "001.json").exists())
        real = dict(cfg, candidate_states=True)
        with self.assertRaises(AssertionError):
            document_proof.digest_case(row, real)
        for worker in row["proofs"]:
            which = {(l0, c): binary for l0, c, binary in worker["hits"]}
            for check in worker["checks"]:
                check["propagated_sha"] = which[check["layer"], check["context"]]
        self.assertEqual(
            document_proof.digest_case(row, real)["candidate_forwards"], 288
        )
        with self.assertRaises(AssertionError):
            document_proof.digest_case(row, cfg)
        row["proofs"][0]["checks"][1]["propagated_sha"] = "wrong"
        with self.assertRaises(AssertionError):
            document_proof.digest_case(row, real)
        for worker in row["proofs"]:
            for check in worker["checks"]:
                del check["propagated_sha"]
        row["proofs"][0]["hits"][0][2] = "other"
        with self.assertRaises(AssertionError):
            document_proof.digest_case(row, cfg)
        row["proofs"].pop(0)
        with self.assertRaises(AssertionError):
            document_proof.digest_case(row, cfg)

    def test_layer_pairs_must_share_energy_and_distinguish_pv_binary(self):
        import document_proof as proofs

        cfg = {
            "pair_protection": True,
            "float_layers": [0, 1, 42, 43, 44, 45, 46, 47],
            "outer_eight": True,
            "route_audit": True,
            "sha": "m",
            "inner_sha": "half",
        }
        routes = {"frozen_rejects": 0, "bits": 2, "diffs": []}
        obs = {
            "layer": 45,
            "context": 24576,
            "sq_norm": 4.0,
            "routes": routes,
            "cpu_l2_delta": 0.0,
        }
        with self.assertRaises(AssertionError):
            proofs.paired_check(obs, cfg)
        obs["mixed_control"] = {
            **obs,
            "sha256": "m",
            "l2": 0.012,
            "sq_error": 4 * 0.012**2,
            "heads": [0.012] * 16,
            "rejection_exact": True,
            "rejects": 0,
            "flag_diff": 0,
        }
        proofs.paired_check(obs, cfg)
        for failure in (
            {"sq_norm": 16.0},
            {"sha256": "half"},
            {"cpu_l2_delta": None},
            {"layer": 44},
        ):
            with self.assertRaises(AssertionError):
                proofs.paired_check(
                    {**obs, "mixed_control": obs["mixed_control"] | failure}, cfg
                )

    def test_grid_requires_same_score_handoff_and_correct_reference(self):
        cfg = {
            "layers": list(range(48)),
            "contexts": [16384, 24576, 32768],
            "wide": False,
            "sha": "pv-narrow",
            "mid_sha": "pv-wide",
            "center_sha256": "pack",
        }
        report = {
            "config": {
                "score_pair": True,
                "wide": True,
                "overlap": True,
                "board": 3,
                "standalone_context": 32768,
                "center_sha256": "pack",
            },
            "completed": True,
            "sha256": {
                "s8": "s8",
                "f16": "f16",
                "pv8": "pv-wide",
                "narrow": "pv-narrow",
            },
            "ranks": {},
        }
        args = SimpleNamespace(board=3)
        for rank in ("0", "1"):
            item = report["ranks"][rank] = {
                "stats": {name: {"repeat": True} for name in ("narrow", "pv8")}
            }
            for case in ("normal", "stress", "boundary"):
                item[case] = {
                    arm: {
                        "reference": ref,
                        "rejection_exact": True,
                        "flag_diff": 0,
                        "error": {"l2": 0.004},
                    }
                    for arm, ref in (("narrow", "s8"), ("pv8", "f16"))
                }
        live.score_grid_config(args, cfg, report, "s8", "f16")
        self.assertTrue(cfg["score_grid"])
        with self.assertRaises(AssertionError):
            live.score_grid_config(
                args, dict(cfg, mid_sha="invalid"), report, "s8", "f16"
            )
        trial = report["ranks"]["1"]["boundary"]["pv8"]
        trial["reference"] = "s8"
        with self.assertRaises(AssertionError):
            live.score_grid_config(args, cfg, report, "s8", "f16")
        trial["reference"] = "f16"
        trial["error"]["l2"] = 0.01
        with self.assertRaises(AssertionError):
            live.score_grid_config(args, cfg, report, "s8", "f16")

    def test_coverage(self):
        rows = evidence.logical_coverage()
        self.assertEqual(rows["8192"]["int8_pairs"], 0)
        self.assertEqual(rows["all"]["pairs"], 32768 * 32769 // 2)
        for end in ("16384", "24576", "32768"):
            entry = rows[end]
            # Every non-first chunk protects 8192 copies of the first
            # 512 keys and 16 causal triangles with side length 512.
            extra = 8192 * 512 + 16 * (512 * 513 // 2)
            self.assertEqual(entry["pairs"] - entry["int8_pairs"], extra)

    def test_l2_and_threshold(self):
        def example(e, den):
            return {"sq_norm": den, "sq_error": e * e * den, "l2": e}

        values = [((0, 0), example(0.01, 4)), ((0, 2), example(0.005, 1))]
        out = audit.aggregate(values)
        self.assertEqual(out["over_budget"], 1)
        self.assertAlmostEqual(out["global_pct"], 100 * math.sqrt(0.000425 / 5))
        self.assertEqual(out["worst_rank_layer"], [0, 0])
        with self.assertRaises(AssertionError):
            audit.aggregate(values + values)
        with self.assertRaises(AssertionError):
            audit.aggregate([((0, 0), dict(example(0.3, 1), l2=0.001))])

    def test_resample_whole_pairs(self):
        first = [100, 4, 8, 14, 33]
        out = audit.paired(first, [v - 2 for v in first])
        self.assertEqual(out["ci95"], [2, 2])
        self.assertEqual(out["positive"], len(first))
        with self.assertRaises(AssertionError):
            audit.paired([2.0, 3.0], [1.0, float("nan")])

    def test_shadow_selection_is_label_independent(self):
        data = [
            {"domain": "a", "length": "long", "sha256": "d", "gold": "A"},
            {"domain": "b", "length": "long", "sha256": "b", "gold": "B"},
            {"domain": "a", "length": "long", "sha256": "c", "gold": "C"},
            {"domain": "a", "length": "short", "sha256": "a", "gold": "D"},
        ]
        self.assertEqual(longbench.shadow_cases(data), [1, 2, 3])
        for row in data:
            row.update(gold="D")
        self.assertEqual(longbench.shadow_cases(data), [1, 2, 3])

    def test_each_worker_hits_the_expected_binary(self):
        cfg = {"mid_sha": "a", "sha": "b"}

        def emit(rank):
            sites = sorted(audit.SITES)
            return {
                "rank": rank,
                "mode": "shadow",
                "hits": [(l, c, "a" if c == 16384 else "b") for l, c in sites],
                "checks": [
                    {
                        "context": c,
                        "layer": l,
                        "rejection_exact": True,
                        "flag_diff": 0,
                        "l2": 0.009,
                    }
                    for l, c in sites
                ],
            }

        proof = [emit(rank) for rank in (0, 1)]
        evidence.verify_shadow_workers(proof, cfg, True)
        proof[1]["checks"][0]["l2"] = 0.01
        with self.assertRaises(AssertionError):
            evidence.verify_shadow_workers(proof, cfg, True)
        # A held-out result must remain reportable even when it misses the budget.
        evidence.verify_shadow_workers(proof, cfg, False)
        proof[1]["hits"][0] = (0, 16384, "b")
        with self.assertRaises(AssertionError):
            evidence.verify_shadow_workers(proof, cfg, False)

    def test_threshold_recovery(self):
        from phase_audit import matched

        a = {(0, 2): 0.01, (1, 3): 0.005, (1, 9): 0.011}
        b = {(0, 2): 0.01, (1, 3): 0.016, (1, 9): 0.003}
        result = matched(a, b)
        self.assertEqual(result["old_worst"], [1, 9])
        self.assertAlmostEqual(result["after_pct"], 0.3)
        self.assertEqual(result["old_over"], 2)
        self.assertEqual(result["new_over"], 1)
        self.assertEqual(result["recovered"], 1)
        b.pop((0, 2))
        with self.assertRaises(AssertionError):
            matched(a, b)

    def test_input_matched_phase_comparison(self):
        from copy import deepcopy

        import phase_audit as p

        group = {
            "n": 96,
            "sq_error": 0.25,
            "sq_norm": 10_000.0,
            "max_l2": 0.009,
            "max_head": 0.012,
            "worst": [0, 0, 2],
            "worst_head": [0, 0, 2, 5],
            "max_row": 0.03,
            "over": [],
            "heads_over": 1,
            "flag_differences": 0,
            "fallback_tiles": 2,
        }
        pv = {
            "board": 3,
            "center_sha256": "v",
            "float_layers": [0, 1, 42, 43, 44, 45, 46, 47],
            "inner_sha": "a",
            "inner_mid_sha": "b",
            "shadow_guard": True,
            "outer_eight": True,
        }
        record = {
            "case": 0,
            "input_token_sha256": "same",
            "output_token_sha256": "frozen",
            "groups": {str(j * 8192): deepcopy(group) for j in (2, 3, 4)},
        }
        old = {"pv": pv, "document_checks": [record]}
        new = deepcopy(old)
        new["pv"]["thresholds"] = "orbit"
        record["groups"]["32768"].update(over=[[0, 0, 2]], max_l2=0.011)
        new["document_checks"][0]["groups"]["16384"].update(
            over=[[0, 0, 2]], max_l2=0.012
        )
        fixtures = {"outer_documents": old, "orbit_documents": new}
        x = p.compare_campaigns(fixtures, "orbit")
        self.assertEqual(x["paired"]["documents"]["recovered"], 1)
        self.assertEqual(x["paired"]["documents"]["still_over"], 0)
        self.assertEqual(x["paired"]["documents"]["new_over"], 1)
        self.assertEqual(x["legacy"]["worst"]["length"], 32768)
        self.assertEqual(x["candidate"]["worst"]["length"], 16384)
        self.assertEqual(x["candidate"]["tensors"], 288)
        self.assertEqual(x["candidate"]["heads"], 4608)
        self.assertEqual(x["candidate"]["prompts_over_budget"], 1)
        self.assertAlmostEqual(x["legacy"]["global_pct"], 0.5)
        new["pv"]["candidate_states"] = True
        with self.assertRaises(AssertionError):
            p.compare_campaigns(fixtures, "orbit")
        new["pv"].pop("candidate_states")
        new["document_checks"][0]["input_token_sha256"] = "other"
        with self.assertRaises(AssertionError):
            p.compare_campaigns(fixtures, "orbit")

    def test_paired_phase_attribution(self):
        import guard_policy
        import phase_pair
        import phase_policy

        policy = {
            "phase": "tail",
            "phase16": "mid",
            "tables": {k: phase_policy.fingerprint(k) for k in phase_pair.LABELS},
        }
        cfg = {"paired_phases": policy, "float_layers": guard_policy.OUTER_EIGHT}
        row = {
            "l2": 0.003,
            "sq_norm": 100,
            "sq_error": 0.0009,
            "heads": [0.003] * 16,
            "flag_diff": 0,
            "routes": {"diffs": [], "bits": 2, "frozen_rejects": 0},
            "rejects": 0,
            "rejection_exact": True,
            "cpu_l2_delta": 0.0,
        }
        data = []
        for rank in range(2):
            for layer in range(48):
                x = {**row, "context": 32768, "rank": rank, "layer": layer}
                if layer not in guard_policy.OUTER_EIGHT:
                    x["phase_pair"] = {
                        k: {**x, "sha256": "tail", "threshold_sha256": v}
                        for k, v in policy["tables"].items()
                    }
                data.append(x)
        prev = data[2]["phase_pair"]["legacy"]
        prev.update(l2=0.02, sq_error=0.04, heads=[0.02] * 16)
        z = phase_pair.extract(data, cfg, 9, 32768)
        self.assertEqual(
            z["legacy"]["tensor"], {"over": 1, "recovered": 1, "new_over": 0}
        )
        self.assertEqual(z["legacy"]["head"]["recovered"], 16)
        self.assertEqual(z["legacy"]["at"], [9, 0, 2, 32768])
        self.assertEqual(z["legacy"]["orbit_here"], 0.003)
        self.assertEqual(z["orbit"]["tensor"]["over"], 0)
        prev["sq_norm"] = 101
        with self.assertRaises(AssertionError):
            phase_pair.extract(data, cfg, 9, 32768)

    def test_phase_coverage(self):
        import phase_policy as p

        self.assertEqual(p.codes("legacy"), tuple(5 * i % 16 for i in range(128)))
        self.assertEqual(len({p.fingerprint(k) for k in p.NAMES}), len(p.NAMES))
        for k in p.NAMES:
            a = p.codes(k)
            for g in range(8):
                self.assertEqual(sorted(a[g * 16 : g * 16 + 16]), list(range(16)))
            for i in range(16):
                self.assertEqual(len(set(a[i::16])), 1 if k == "legacy" else 8)
        for k in ["rotate", "xor"]:
            for i in range(64):
                self.assertEqual(abs(p.codes(k)[i] - p.codes(k)[i + 64]), 8)
        with self.assertRaises(ValueError):
            p.codes("adaptive")

    def test_unseen_records(self):
        import document_proof as proof
        import format_stress as f

        self.assertEqual(f.TOTAL, 96)
        cfg = {
            "benchmark": f.FORMAT,
            "audit_set": "format",
            "outer_eight": True,
            "all_documents": True,
            "route_audit": True,
        }
        rows = []
        for i in range(f.TOTAL):
            width, shift = f.spec(i)
            rows.append(
                {
                    "width": width,
                    "shift": shift,
                    "table": str(width),
                    "prefix": 40 + shift,
                    "complete_rows": 32700 // width,
                    "sha256": str(i),
                }
            )
        manifest = {"rows": rows, "format": f.FORMAT}
        self.assertEqual(
            proof.prompt_digests(cfg, manifest), list(map(str, range(f.TOTAL)))
        )
        rows[-1]["table"] = "wrong"
        with self.assertRaises(AssertionError):
            proof.prompt_digests(cfg, manifest)

    def test_row255_matched_pool(self):
        import guard_policy
        import phase_audit

        def metric(value):
            return {
                "sq_error": value**2,
                "sq_norm": 1.0,
                "l2": value,
                "max_row": value * 0.9 + 0.02,
            }

        # Most large errors below are injected into the protected layers.
        # Do not count them as wins for INT8.
        docs = {}
        for tag in ("real", "grid0", "grid1", "grid2"):
            for kind, sizes in (("mid", [16384]), ("tail", [24576, 32768])):
                dest = docs["orbit_" + tag + "_" + kind + "_torch"] = []
                for ctx in sizes:
                    for rank in range(2):
                        for layer in range(48):
                            safe = layer in guard_policy.OUTER_EIGHT
                            dest.append(
                                {
                                    "arm": "inner16" if safe else "pv8",
                                    "rank": rank,
                                    "layer": layer,
                                    "context": ctx,
                                    "rows": 8192,
                                    "heads": 16,
                                    "route_diff": 0,
                                    "fallback_rows": 0,
                                    "contract": metric(0.004),
                                    "vs_c8": metric(0.003),
                                    "row255_vs_c8": metric(
                                        0.8 if safe else (0.2 if layer == 8 else 0.01)
                                    ),
                                }
                            )
        check = phase_audit.jointly_verified
        result = check(docs, "orbit")["all"]
        self.assertEqual((result["outputs"], result["mixed"]), (1152, 960))
        self.assertEqual(result["reduced"], 960)
        self.assertEqual(result["new_lt_one_in_large"], 24)
        self.assertAlmostEqual(result["same_contract"]["global_pct"], 0.4)
        self.assertEqual(result["old_mixed"]["peak"]["layer"], 8)
        self.assertAlmostEqual(result["old_mixed"]["peak"]["vs_c8_pct"], 0.3)
        self.assertGreater(result["vs_c8"]["max_row_pct"], 1.0)
        self.assertEqual(result["direct_only"]["n"], 960)
        self.assertEqual(result["old_ge_twenty_with_fallback"], 0)
        dest[8]["fallback_rows"] = 128
        combined = check(docs, "orbit")["all"]
        self.assertEqual(combined["direct_only"]["n"], 959)
        self.assertEqual(combined["old_ge_twenty_with_fallback"], 1)
        dest[0]["row255_vs_c8"]["sq_norm"] = 2.0
        with self.assertRaises(AssertionError):
            check(docs, "orbit")
        del docs["orbit_real_tail_torch"]
        self.assertIsNone(check(docs, "orbit"))

    def test_schedule_peer_tracks_exactly_one_recipe(self):
        import layer_order
        import phase_pages
        import schedule_peer as peer
        import vector_study

        registry = mock.patch.dict(vector_study.CASES)
        registry.start()
        self.addCleanup(registry.stop)
        cfg = {
            "thresholds": "orbit",
            "threshold_sha256": phase_pages.fingerprint("orbit"),
            "names": ["pv8", "inner16", "prior8", "prior16"],
            "advance_tiles": True,
            "vendor": True,
            "guard_test": True,
            "ready": True,
            "order_source": layer_order.signature(),
            "standalone_context": 32768,
        }
        for name in (
            "fast3",
            "offset",
            "den_fold",
            "merge32",
            "flatload",
            "pipe2",
            "balance3",
        ):
            cfg["peer_schedule"] = peer.describe([name], 32768)
            self.assertEqual(peer.validate(cfg, 32768), name)
        with self.assertRaises(AssertionError):
            peer.validate(cfg | {"vector_study": ["balance3"]}, 32768)
        cfg["peer_schedule"]["vector_probe"] = "a" * 64
        with self.assertRaises(AssertionError):
            peer.validate(cfg, 32768)
        with self.assertRaises(ValueError):
            peer.describe(["flatload"], 16384)
        with self.assertRaises(AssertionError):
            peer.describe(["fast3", "fast3"], 32768)

    def test_fixed_probe_requires_both_archived_and_current_binaries(self):
        import schedule_peer as peer

        meta = {
            name: name
            for name in (
                "thresholds",
                "page_source",
                "threshold_source",
                "threshold_sha256",
                "private",
                "board",
            )
        }
        hashes = {
            name: name + "1" for name in ("s8", "prior8", "prior16", "pv8", "inner16")
        }
        base = {
            "config": meta | {"peer_schedule": "selection"},
            "sha256": hashes,
            "ranks": {"0": {"sha256": "A"}, "1": {"sha256": "B"}},
        }
        old = {
            "config": meta | {"contexts": [32768]},
            "sha256": hashes | {"deep": "archived", "pv8": "old", "inner16": "old16"},
            "ranks": base["ranks"],
            "completed": True,
        }
        run = {
            "config": base["config"]
            | {"contexts": [32768], "vendor": True, "ready": True, "guard_test": True},
            "sha256": hashes | {"deep": "archived"},
            "completed": True,
            "ranks": base["ranks"],
        }
        with mock.patch.object(peer, "validate", return_value="selection"):
            peer.fixed_pair(run, base, old)
            for mode in ("pv8", "deep", "s8", "inner16", "prior8", "prior16"):
                corrupt = run | {"sha256": run["sha256"] | {mode: "wrong"}}
                with self.assertRaises(AssertionError):
                    peer.fixed_pair(corrupt, base, old)
            with self.assertRaises(AssertionError):
                peer.fixed_pair(
                    run | {"ranks": {"0": {"sha256": "B"}, "1": {"sha256": "A"}}},
                    base,
                    old,
                )
            run["config"]["panel"] = old["config"]["panel"] = "doc"

            def record(i):
                return {
                    "rank": i // 48,
                    "layer": i % 48,
                    "context": 32768,
                    "metrics": {"deep": {"l2": i / 100.0, "flag_diff": 0}},
                }

            run["records"] = [record(i) for i in range(96)]
            old["records"] = [record(i) for i in reversed(range(96))]
            peer.fixed_pair(run, base, old)
            run["records"][37]["metrics"]["deep"]["flag_diff"] = 1
            with self.assertRaises(AssertionError):
                peer.fixed_pair(run, base, old)

    def test_confirmation_requires_full_scoring_with_timed_objects(self):
        import confirm_quality as c

        same = {f: f for f in c.SAME}
        objects = {k: k for k in ("sha", "mid_sha", "inner_sha", "inner_mid_sha")}
        cfg = dict(
            **objects,
            thresholds="orbit",
            no_expand=True,
            outer_eight=True,
            benchmark=None,
            natural=False,
            recall=None,
        )
        speed = same | {"completed": True, "pv": cfg}
        for task, (bench, n, _) in c.RUNS.items():
            current = cfg | {"recall": [0, n], "natural": True, "benchmark": bench}
            if task == "reserve_recall":
                current["reserve_table"] = True
            data = same | {
                "pv": current,
                "completed": False,
                "retrieval": [None] * n,
                "retrieval_completed": True,
            }
            self.assertEqual(c.check_objects(data, speed, task), objects)
            for k in objects:
                with self.assertRaises(AssertionError):
                    c.check_objects(data | {"pv": current | {k: "other"}}, speed, task)
            with self.assertRaises(AssertionError):
                c.check_objects(data | {"retrieval_completed": False}, speed, task)
            with self.assertRaises(AssertionError):
                c.check_objects(
                    data
                    | {"pv": current | {"reserve_table": task != "reserve_recall"}},
                    speed,
                    task,
                )
            data["retrieval"].pop()
            with self.assertRaises(AssertionError):
                c.check_objects(data, speed, task)

    def test_balanced_layer_order(self):
        import layer_order

        def samples(functions, rounds):
            names = tuple(functions)
            for i in range(rounds):
                s = i % len(names)
                for k in names[s:] + names[:s]:
                    functions[k]()
            return {k: [480.0] * rounds for k in names}

        calls = []
        graphs = {
            k: (lambda k=k: calls.append(k))
            for k in ("s8", "pv8", "inner16", "cann", "shift")
        }
        cfg = {
            "layer_order": 12,
            "order_source": layer_order.signature(),
            "vector_study": ["shift"],
        }
        report = layer_order.measure("s8", cfg, graphs, samples)
        self.assertEqual(report["calls"]["inner16"], 12 * (48 + 8 + 8))
        self.assertEqual(report["calls"]["pv8"], 12 * (48 + 40))
        self.assertEqual(report["calls"]["shift"], 12 * 40)
        self.assertEqual(
            calls[4 * 48 : 5 * 48], ["inner16"] * 2 + ["pv8"] * 40 + ["inner16"] * 6
        )
        self.assertEqual(sum(report["calls"].values()), 12 * 6 * 48)
        plans = layer_order.policies("s8", ["shift"])
        with self.assertRaises(AssertionError):
            layer_order.check(report, plans, 11)
        report["plans"]["guard"][47] = "pv8"
        with self.assertRaises(AssertionError):
            layer_order.check(report, plans, 12)
        with self.assertRaises(KeyError):
            layer_order.measure("f16", cfg, graphs, samples)

    def test_vector_interactions_are_the_complete_cube(self):
        import itertools

        import vector_interactions as v

        factors = ["offset", "rows16", "shift"]
        cases = v.register()
        self.assertEqual(
            {frozenset(val) for val in v.EXTRA.values()},
            {
                frozenset(sub)
                for n in (2, 3)
                for sub in itertools.combinations(factors, n)
            },
        )
        cfg = {"vector_study": [*factors, *v.EXTRA]}
        cfg["interactions"] = v.definitions(cfg["vector_study"])
        v.verify(cfg)
        self.assertEqual(tuple(cfg["interactions"]["cases"]["fast3"]), cases["fast3"])
        cfg["interactions"]["cases"]["fast3"].pop()
        with self.assertRaises(AssertionError):
            v.verify(cfg)
        v.verify({"vector_study": factors})

    def test_vector_probes_leave_p_and_denominator_intact(self):
        import phase_pages
        import vector_study as v

        self.assertEqual(len(v.signature()), 64)
        src = Path(__file__).parent / "kernels/c8_paged_int8_pv_vector.cce"
        with TemporaryDirectory() as tmp:
            temp = Path(tmp) / "vector.cce"
            temp.write_bytes(src.read_bytes())
            with self.assertRaises(AssertionError):
                v.specialize(temp, "quarter")
            phase_pages.specialize(temp, "orbit")
            base = temp.read_text()
            all_variants = set()
            for key, switches in v.CASES.items():
                temp.write_text(base)
                v.specialize(temp, key)
                actual = temp.read_text()
                all_variants.add(actual)
                self.assertEqual("vcmax(bc + i" in actual, "quarter" in switches)
                self.assertEqual("32768 + 256;" in actual, "shift" in switches)
                self.assertEqual("rows = 16;" in actual, "rows16" in switches)
                self.assertEqual("PV_BLOCK_MAX 1" in actual, "groupmax" in switches)
                self.assertEqual("PV_OFFSET 1" in actual, "offset" in switches)
                self.assertEqual(actual.count("((band * 5) & 15)"), 1)
                for fragment in ("vexp(", "vconv_f162s8f(", "vcadd(", "vmla("):
                    self.assertEqual(actual.count(fragment), base.count(fragment))
                self.assertEqual(
                    actual.count("wait_flag(PIPE_MTE3, PIPE_V, EVENT_ID5)"),
                    1 if "quarter" in switches else 2,
                )
                if "rows16" in switches:

                    def addresses(rows):
                        return {
                            (
                                (i & 3) * 128 + (i >> 2) * rows * 512 + r * 512,
                                (i >> 2) * rows * 16 + r * 16,
                            )
                            for i in range(256 // rows)
                            for r in range(rows)
                        }

                    self.assertEqual(addresses(16), addresses(32))
                with self.assertRaises(AssertionError):
                    v.specialize(temp, key)
            self.assertEqual(len(all_variants), len(v.CASES))

    def test_phase_page_schedule(self):
        import phase_bias
        import phase_pages as p

        for k in p.PAGED:
            cfg = {
                "thresholds": k,
                "threshold_sha256": p.fingerprint(k),
                "advance_tiles": True,
            }
            p.check_live(cfg, k)
            with self.assertRaises(ValueError):
                p.check_live(cfg, "legacy")
            with self.assertRaises(ValueError):
                p.check_live({}, k)
            with self.assertRaises(AssertionError):
                p.check_live({**cfg, "threshold_sha256": "0"}, k)
            a = p.order(k)
            steps = 16 if k == "orbit" else 8
            self.assertEqual(len(a), 16 * (steps + 8))
            self.assertEqual(a[-128:], a[:128])
            chunks = []
            for i in range(steps):
                base = (i * (5 if k == "orbit" else 3)) % steps * 16
                seg = a[base : base + 128]
                self.assertEqual(sorted(seg), sorted(list(range(16)) * 8))
                chunks.extend(seg * 4)
            self.assertEqual(chunks, phase_bias.trial_table(k, steps * 512))
            for c in range(512):
                self.assertEqual(len(set(chunks[c::512])), steps)
            with TemporaryDirectory() as tmp:
                src = Path(__file__).parent / "kernels/c8_paged_int8_pv_vector.cce"
                temp = Path(tmp) / "vector.cce"
                temp.write_bytes(src.read_bytes())
                p.specialize(temp, k)
                self.assertEqual("bf16 + 4 * Dim" in temp.read_text(), k == "orbit")
                self.assertEqual(temp.read_text().count("auto *order ="), 1)
                with self.assertRaises(AssertionError):
                    p.specialize(temp, k)

    def test_archived_overlay_composition(self):
        root = Path(__file__).resolve().parent.parent.parent.parent
        src = (
            root
            / "backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/prepare_overlay.py"
        )
        if not src.exists():
            self.skipTest("source checkout required for C8 staging check")
        build = runpy.run_path(str(src))["stage_overlay"]
        replace = runpy.run_path(str(root / "benchmarks/ascend_910c/attention.py"))[
            "replace_once"
        ]
        tag = "        report['shadow_only'] = True"
        for variant in (
            "pair",
            "ext_four",
            "trace_decode",
            "trace_segments",
            "vector_timing",
            "vector_documents",
            "vector_qa",
            "vector_text",
            "vector_recall",
            "vector_segments",
            "layer_grid",
            "layer_question",
            "choice_test",
            "layer_text",
            "layer_recall",
            "candidate_states",
            "source_shadow",
            "retrieval_shadow",
            "format_shadow",
            "paired_phases",
            "ext_qa4",
            "ext_all4",
            "ext_text4",
            "panel_prompt",
            "three",
            "four",
            "gate",
            "doc",
            "doc4",
            "all4",
            "qa",
            "qa3",
            "qa4",
            "text4",
            "grid",
            "qgrid",
            "tgrid",
        ):
            vector = variant.startswith("vector_")
            vector_recall = variant == "vector_recall"
            if vector:
                variant = {
                    "vector_timing": "ext_four",
                    "vector_segments": "trace_segments",
                    "vector_documents": "ext_all4",
                    "vector_qa": "ext_qa4",
                    "vector_text": "ext_text4",
                    "vector_recall": "ext_qa4",
                }[variant]
            paired_phases = variant == "paired_phases"
            if paired_phases:
                variant = "format_shadow"
            doc_set = variant.split("_")[0] if variant.endswith("_shadow") else None
            on_policy = variant == "candidate_states"
            if doc_set or on_policy:
                variant = "ext_all4"
            trace = variant == "trace_decode"
            segments = variant == "trace_segments"
            if trace or segments:
                variant = "ext_four"
            choice_test = variant == "choice_test"
            if choice_test:
                variant = "ext_qa4"
            layer_grid = variant.startswith("layer_")
            layer_recall = variant == "layer_recall"
            if layer_grid:
                variant = {
                    "layer_grid": "ext_four",
                    "layer_text": "ext_text4",
                    "layer_question": "ext_qa4",
                    "layer_recall": "ext_qa4",
                }[variant]
            extended = variant.startswith("ext_")
            variant = variant.removeprefix("ext_")
            natural = variant in (
                "panel_prompt",
                "doc",
                "doc4",
                "all4",
                "qa",
                "qa3",
                "qa4",
                "text4",
                "qgrid",
                "tgrid",
            )
            args = SimpleNamespace(
                heldout=False,
                transfer=variant == "panel_prompt",
                shift=False,
                float_qk=variant == "panel_prompt",
                no_expand=True,
                direct_v=False,
                private=True,
                retrieval_panel=None,
                thresholds="legacy",
                recall=[0, 387] if natural and variant != "panel_prompt" else None,
                natural=natural,
                matched=False,
                rounds=0 if natural else 12,
                three_way=variant
                in ("three", "four", "gate", "qa3", "qa4", "doc4", "all4", "text4"),
                document_check=variant in ("doc", "doc4", "all4"),
                longbench=natural and variant not in ("panel_prompt", "text4", "tgrid"),
                continuation=variant in ("text4", "tgrid"),
            )
            cfg = {
                "no_expand": True,
                "mid_sha": "m",
                "contexts": [16384, 24576, 32768],
                "layers": list(range(48)),
            }
            if variant in ("four", "gate", "qa4", "doc4", "all4", "text4"):
                cfg["float_layers"] = [0, 1, 42, 43]
            if doc_set:
                cfg.update(audit_set=doc_set, route_audit=True)
                args.longbench = False
                args.continuation = doc_set == "source"
                args.recall = [
                    0,
                    {"format": 96, "source": 344, "retrieval": 216}[doc_set],
                ]
            if paired_phases:
                cfg.update(paired_phases={"phase": "test"}, thresholds="orbit")
                args.thresholds = "orbit"
            if on_policy:
                cfg.update(route_audit=True, candidate_states=True)
            if vector:
                if vector_recall:
                    args.longbench = False
                    args.recall = [0, 216]
                cfg["vector_trial"] = {"phase": {"sha": "trial"}}
                if args.document_check:
                    cfg["peer_control"] = {"peer": "A", "peer16": "B"}
                if not natural:
                    args.rounds = 24
            if choice_test:
                cfg["choice_probe"] = True
            if segments:
                cfg["observe_segments"] = True
                args.rounds = 24
            if trace:
                cfg["observe_decode"] = True
                args.rounds = 24
            if layer_grid:
                cfg["guard_grid"] = True
                args.rounds = 0 if natural else 24
                if layer_recall:
                    args.longbench = False
                    args.recall = [0, 216]
            if extended:
                cfg["outer_eight"] = True
                cfg["float_layers"] = [0, 1, 42, 43, 44, 45, 46, 47]
            if variant == "panel_prompt":
                cfg["panel_prompt"] = "prompt"
            if variant == "all4":
                cfg.update(all_documents=True, shadow_guard=True)
            if variant in ("grid", "qgrid", "tgrid"):
                cfg["score_grid"] = True
                args.rounds = 0 if natural else 24
            if variant == "gate":
                cfg["gate_check"] = True
                args.rounds = 0
            with (
                TemporaryDirectory() as work,
                mock.patch.object(longbench, "deploy"),
                mock.patch.object(continuation, "stage_files"),
            ):
                stage = Path(work) / "overlay"
                build(stage)
                live.patch(SimpleNamespace(replace_once=replace), stage, args, cfg)
                code = (stage / "bench_c8_vllm_32k.py").read_text()
                self.assertEqual('"decode_trace":detail' in code, trace)
                self.assertEqual('"segment_trace":segments' in code, segments)
                self.assertEqual("choice_probe.start" in code, choice_test)
                d = (stage / "c8_live_joint.py").read_text()
                for key in ("phase16", "phase"):
                    self.assertEqual(f'binaries["{key}"]' in d, paired_phases or vector)
                for key in ("peer", "peer16"):
                    self.assertEqual(
                        f'binaries["{key}"]' in d, bool(cfg.get("peer_control"))
                    )
                if choice_test:
                    self.assertIn("choice_probe.finish", code)
                    self.assertIn("fixed-five-option-scores-v1", code)
                    self.assertNotIn("No forced tokens", code)
                if segments:
                    self.assertIn(
                        "segment_probe.record",
                        (stage / "live_fused_rope.py").read_text(),
                    )
                    self.assertIn(
                        "segment_probe.record", (stage / "live_probe.py").read_text()
                    )
                    self.assertTrue((stage / "segment_probe.py").is_file())
                if doc_set:
                    self.assertIn("PV_DOC", code)
                    self.assertEqual("in texts(0,344)" in code, doc_set == "source")
                    self.assertEqual(
                        'token_hash(ids) == meta["sha256"]' in code, doc_set == "format"
                    )
                    self.assertEqual(
                        "from format_stress import input_rows" in code,
                        doc_set == "format",
                    )
                    self.assertNotIn("text_score=stop(", code)
                if layer_grid:
                    self.assertIn("guard_policy.grid_hash(pv_cfg,mode,i,c)", code)
                    self.assertIn("modes = guard_policy.GRID", code)
                    self.assertEqual("result[mode]['frozen_calls']" in code, natural)
                    self.assertEqual("result[mode]['floating_calls']" in code, natural)
                    self.assertIn(
                        "layer_id == 2", (stage / "c8_live_joint.py").read_text()
                    )
                    self.assertEqual(
                        code.count('label.startswith(("pv-guard-", "pv-keep2-"))'), 3
                    )
                    self.assertIn('1 if label.startswith("pv-keep2-")', code)
                elif vector and variant != "all4":
                    self.assertIn("modes = vector_pair.ARMS", code)
                    self.assertIn("vector_pair.expected(pv_cfg,mode,i,c)", code)
                    self.assertEqual(
                        code.count(
                            'label.startswith(("pv-inner16-", "pv-guard-", "pv-trial-"))'
                        ),
                        3,
                    )
                    self.assertIn(
                        "live_probe.MODE not in ('trial','inner16','guard')", d
                    )
                elif extended and variant != "all4":
                    self.assertEqual(
                        code.count('label.startswith(("pv-inner16-", "pv-guard-"))'), 3
                    )
                    self.assertNotIn(
                        'label.startswith(("pv-int8-", "pv-guard-"))', code
                    )
                if variant == "all4":
                    self.assertIn(
                        "20s 12600s docker run", (stage / "run.sh").read_text()
                    )
                    self.assertIn("store_doc(output, row, pv_cfg)", code)
                    self.assertEqual(
                        code.count('label.startswith("pv-doc-")'), 3 if on_policy else 0
                    )
                    if on_policy:
                        self.assertIn(
                            "'candidate-shadow' if pv_cfg.get('candidate_states')", code
                        )
                if variant == "panel_prompt":
                    self.assertIn("longbench-32k-panel", code)
                    self.assertIn("panel-prompt.bin", code)
                    self.assertNotIn("from heldout import code_prompt", code)
                self.assertEqual("orders[i % 6]" in code, variant == "three")
                self.assertEqual(
                    "orders[i % 24]" in code, variant in ("gate", "four", "grid")
                )
                self.assertEqual("gate_check_completed" in code, variant == "gate")
                self.assertEqual(
                    "documents_completed" in code, variant in ("doc", "doc4", "all4")
                )
                self.assertEqual(
                    "retrieval_completed" in code,
                    variant in ("qa", "qa3", "qa4", "text4", "qgrid", "tgrid"),
                )
                self.assertEqual("orders[case % 6]" in code, variant == "qa3")
                self.assertEqual('print("QA3"' in code, variant == "qa3")
                self.assertEqual(
                    "orders[case % 24]" in code,
                    variant in ("qa4", "text4", "qgrid", "tgrid"),
                )
                self.assertEqual(
                    "text_score=stop(" in code, variant in ("text4", "tgrid")
                )
                self.assertEqual(
                    "i in pv_cfg['float_layers']" in code,
                    not layer_grid
                    and not (vector and variant != "all4")
                    and variant in ("four", "gate", "qa4", "doc4", "all4", "text4"),
                )
                self.assertEqual('print("SCORE4"' in code, variant == "qgrid")
                self.assertEqual(
                    "mode=='wide'" in code, variant in ("grid", "qgrid", "tgrid")
                )
                if variant == "panel_prompt":
                    self.assertIn("natural_frozen_sha", code)
                    self.assertIn(tag, code)
                elif natural:
                    self.assertNotIn(tag, code)
                else:
                    self.assertIn(tag, code)

    def test_qa_does_not_filter_unparsed_answers(self):
        def row(i, choice, length=128):
            return {
                "uid": i,
                "gold": "A",
                "predicted": choice,
                "output_token_sha256": f"{i}-{choice}",
                "correct": int(choice == "A"),
                "tokens_before_eos": length,
            }

        old = [row(1, "A"), row(2, "A"), row(3, None), row(4, "D")]
        new = [row(1, None), row(2, "D"), row(3, "A"), row(4, "D")]
        out = audit.qa_comparison(old, new)
        self.assertEqual(out["delta"], -25.0)
        self.assertEqual(out["both_parsed"], {"gain": 0, "loss": 1})
        self.assertEqual(out["one_unparsed"]["loss_at_limit"], 1)
        self.assertEqual(out["identical_128_tokens"], 1)
        with self.assertRaises(AssertionError):
            audit.qa_comparison(old, new[::-1])

    def test_decoder(self):
        for text in ["The correct answer is (B).", "**The correct answer is B**."]:
            self.assertEqual(longbench.extract(text), "B")
        self.assertIsNone(longbench.extract("A or B"))
        self.assertIsNone(longbench.extract("The correct answer is (E)"))

    def test_counter_measurements_are_isolated(self):
        with self.assertRaises(AssertionError):
            audit.op({"config": {"diagnose": True, "mid": False}})


class LayerSafety(unittest.TestCase):
    def test_quantized_layers_report_head_and_row_tails_separately(self):
        from layer_spread import describe

        row = {
            "case": 0,
            "rank": 1,
            "layer": 3,
            "context": 32768,
            "l2": 0.003,
            "sq_error": 9e-6,
            "sq_norm": 1,
            "p99": 0.008,
            "max_row": 0.015,
            "rejects": 0,
            "heads": [0.003] * 16,
        }
        d = describe(
            [
                row,
                {
                    **row,
                    "case": 9,
                    "rejects": 1,
                    "p99": 0.01,
                    "heads": [0.01] + [0.002] * 15,
                },
            ]
        )
        self.assertEqual(d["n_ge_one"], 0)
        self.assertEqual(d["heads_ge_one"], 1)
        self.assertEqual(d["head_exceptions_by_layer"], {"3": 1})
        self.assertEqual(d["n_p99_row_ge_one"], 1)
        self.assertEqual(d["max_head_at"], [9, 1, 3, 32768, 0])
        self.assertAlmostEqual(d["global_pct"], 0.3)
        self.assertAlmostEqual(d["fallback_pct"], 100 / 2048)


class NaturalTiming(unittest.TestCase):
    def test_event_order_and_clock(self):
        import prompt_latency as p

        sample = b"FLAGOS_E2E_SAMPLE c8_combined pv-frozen-recall-1 "
        metrics = b"{'prefill_s': 1.4, 'decode_s': 0.508, 'wall_s': 2, 'tpot_ms': 4, 'generation_tokens_per_s':64}\n"
        request = b"FLAGOS_E2E_REQUEST c8_combined pv-frozen-recall-1\n"
        both = request + sample + metrics
        raw = b"ignored\n" + both + b"FLAGOS_E2E_REQUEST bf16-after warm-2\n"
        rows, filtered = p.parse(raw)
        self.assertEqual(filtered, both)
        self.assertEqual(
            rows, [("c8_combined", "pv-frozen-recall-1", [1400, 508, 2000])]
        )
        for invalid in (
            request,
            sample + metrics,
            request + both,
            both.replace(b"0.508", b"0.507"),
            both.replace(b":64", b":99"),
            request + sample.replace(b"-1", b"-2") + metrics,
        ):
            with self.assertRaises(AssertionError):
                p.parse(invalid)

    def test_layer_grid_measurement_cost(self):
        import guard_policy as gp
        import prompt_latency as p

        conf = {
            "guard_grid": True,
            "outer_eight": True,
            "float_layers": list(gp.OUTER_EIGHT),
            "baseline": audit.S8,
            "frozen_mid_sha": audit.F16,
            "inner_sha": "m",
            "inner_mid_sha": "m16",
            "mid_sha": "p16",
            "sha": "p",
        }
        ref = {"physical_devices": [6, 7], "completed": True, "retrieval": []}
        replay = {
            "pv": conf,
            "physical_devices": [6, 7],
            "retrieval_completed": True,
            "retrieval": [],
        }
        b, t = [], []
        for i, names in enumerate((gp.GRID, gp.GRID[::-1])):
            key = {"case": i, "input_token_sha256": str(i)}
            ref["retrieval"].append(key)
            b.append(("bf16-after", f"recall-{i}", [20, 10, 30]))
            x = {**key, "order": names}
            for name in names:
                ms = {"frozen": 18, "guard": 14, "keep2": 15, "guard4": 13}[name]
                t.append(("c8_combined", f"pv-{name}-recall-{i}", [ms, 10, ms + 10]))
                x[name] = {
                    "calls": [0 if name == "frozen" else 144] * 2,
                    "graph_replays": 127,
                    "floating_calls": [
                        {"guard": 24, "guard4": 12, "keep2": 24}.get(name, 0)
                    ]
                    * 2,
                    "frozen_calls": [3 if name == "keep2" else 0] * 2,
                }
            replay["retrieval"].append(x)
        report = p.summarize(ref, replay, b, t)["phases"]["prefill_s"]
        self.assertEqual(report["keep2_cost"]["delta"], 1)
        self.assertEqual(report["guard_cost"]["delta"], 1)
        self.assertEqual(report["keep2_vs_c8"]["delta"], 3)
        self.assertNotIn("inner16_minus_guard_ms", report)
        replay["retrieval"][1]["keep2"]["frozen_calls"] = [0, 0]
        with self.assertRaises(AssertionError):
            p.align(ref, replay, b, t)

    def test_matching_case_and_graph(self):
        import prompt_latency as p

        ref = {"physical_devices": [6, 7], "completed": True, "retrieval": []}
        replay = {
            "physical_devices": [6, 7],
            "retrieval_completed": True,
            "retrieval": [],
        }
        replay["pv"] = {"float_layers": [0, 1, 42, 43]}
        b, t = [], []
        for i, names in enumerate((p.CANDIDATES, p.CANDIDATES[::-1])):
            key = {"case": i, "input_token_sha256": str(i)}
            ref["retrieval"].append(key)
            b.append(("bf16-after", f"recall-{i}", [1, 2, 3]))
            x = {**key, "order": names}
            for name in names:
                t.append(("c8_combined", f"pv-{name}-recall-{i}", [1, 2, 3]))
                x[name] = {
                    "calls": [0 if name == "frozen" else 144] * 2,
                    "graph_replays": 127,
                    "floating_calls": [{"guard": 12, "inner16": 144}.get(name, 0)] * 2,
                }
            replay["retrieval"].append(x)
        out, order = p.align(ref, replay, b, t)
        self.assertEqual(order, [False, True])
        self.assertEqual(len(out["guard"]), 2)
        with self.assertRaises(AssertionError):
            p.align(ref, replay, b, t[::-1])
        replay["retrieval"][0]["guard"]["floating_calls"][1] = 0
        with self.assertRaises(AssertionError):
            p.align(ref, replay, b, t)


@unittest.skipUnless(importlib.util.find_spec("torch"), "CPU torch required")
class Arithmetic(unittest.TestCase):
    def test_output_change_uses_matched_wide_control(self):
        import torch

        import pv_delta

        ref = torch.ones(3, 2, 4, dtype=torch.bfloat16)
        fp = ref * 2
        mixed = fp.clone()
        mixed[:, 1] = 1
        vals = pv_delta.measure(mixed, fp, ref)
        self.assertEqual(vals["same"], 12)
        self.assertEqual(vals["head_l2"], [0, 0.5])
        self.assertEqual(vals["pv_only_sq"], 12)
        self.assertEqual(vals["mixed_sq"], 12)
        self.assertEqual(vals["rewrite_sq"], 24)
        self.assertEqual(vals["cross"], -12)

    def test_mass_uses_pre_quantization_weights(self):
        import torch

        from boundary_mass import log_mass

        x = torch.full((2, 32768), -torch.inf)
        x[:, :1024] = 1.0
        x[1, 0] = 53.0
        frozen, mixed = log_mass(x, x, torch.tensor([0, 1]))
        self.assertAlmostEqual(float(frozen[0]), 1 + math.log(1024), places=5)
        self.assertTrue(torch.allclose(mixed, frozen, atol=0.002, rtol=0))
        self.assertEqual((mixed > 52).tolist(), [False, True])

    def test_subflags_can_differ_without_changing_fallback(self):
        import torch

        old = torch.ones((1024, 2), dtype=torch.bool)
        old[0, 0] = False
        old[-1, 1] = False
        new = old.clone()
        new[0, 1] = False
        new[128, 0] = False
        new[-1, 1] = True
        d = torch.zeros((8192, 16))
        n = torch.ones_like(d)
        d[1, 2] = 2
        d[-1, -1] = 3
        report = document_proof.routing(old, new, d, n)
        self.assertEqual([a["sq_error"] for a in report["diffs"]], [0, 2, 3])
        row = {
            "routes": report,
            "cpu_l2_delta": 0.0,
            "flag_diff": 3,
            "rejects": 2,
            "rejection_exact": True,
        }
        self.assertEqual(document_proof.check_routes(row), (1, 1))
        with self.assertRaises(AssertionError):
            document_proof.check_routes(dict(row, rejection_exact=False))
        with self.assertRaises(AssertionError):
            document_proof.check_routes(dict(row, cpu_l2_delta=None))

    def test_shadow_reduction_includes_end_of_each_half(self):
        import torch

        base = torch.ones(8192, 16, 128, dtype=torch.bfloat16)
        cand = base.clone()
        selected = torch.zeros(8192, 16, dtype=torch.bool)
        cand[4095, 5, 127] += 1
        cand[8191, 3, 0] += 1
        d, n, ok, delta = document_proof.measure(base, cand, selected, False)
        self.assertTrue(ok)
        self.assertIsNone(delta)
        self.assertEqual(float(d.sum()), 2.0)
        self.assertEqual(float(n.sum()), 8192 * 16 * 128.0)
        selected[4095, 5] = True
        _, _, ok, delta = document_proof.measure(base, cand, selected, False)
        self.assertFalse(ok)
        self.assertEqual(delta, 0.0)

    def test_panel_context(self):
        from contract import replay_context

        for ctx in (16384, 24576, 32768):
            cfg = {"standalone_context": ctx, "mid": ctx == 16384, "vendor": True}
            self.assertEqual(replay_context(cfg, 32768), ctx)
            with self.assertRaises(AssertionError):
                replay_context(dict(cfg, standalone_context=None), 32768)
        for contexts in ([16384], [24576, 32768]):
            cfg = {
                "standalone_context": None,
                "mid": contexts[0] == 16384,
                "vendor": False,
                "panel": "sample",
                "contexts": contexts,
            }
            self.assertEqual(replay_context(cfg, 32768), max(contexts))
            with self.assertRaises(AssertionError):
                replay_context(dict(cfg, mid=not cfg["mid"]), 32768)

        cfg = {
            "standalone_context": None,
            "mid": False,
            "vendor": False,
            "panel": "sample",
            "contexts": [32768],
            "wide": False,
            "fixed_control": True,
        }
        self.assertEqual(replay_context(cfg, 32768), 32768)
        for wrong in (
            {"contexts": [24576, 32768]},
            {"mid": True},
            {"wide": True},
            {"fixed_control": False},
        ):
            with self.assertRaises(AssertionError):
                replay_context(cfg | wrong, 32768)

    def test_archived_gain_binary(self):
        import json

        import run

        source = Path(run.HERE).parent / "throughput_results.json"
        if not source.is_file():
            self.skipTest("need archived throughput record")
        data = json.loads(source.read_bytes())
        for name in ("deep", "repeat"):
            self.assertEqual(
                data[name]["binary_sha256"]["paged_int8_pv"], run.FIXED_SHA
            )

    def test_text_log_likelihood(self):
        import torch

        logits = torch.tensor([[1.0, 0.0, 0.0]])
        a = continuation.measure([logits] * 128, [0] * 96 + [1] * 32)
        self.assertEqual(a["correct"], 96)
        self.assertAlmostEqual(a["nll"], math.log(math.e + 2) - 0.75)
        self.assertAlmostEqual(a["nll_by_32"][-1] - a["nll_by_32"][0], 1)

    def test_cube_bias_and_exact_range(self):
        import torch

        gen = torch.Generator().manual_seed(1204)
        v = torch.randint(-127, 128, (512, 128), generator=gen, dtype=torch.int32)
        codes = torch.randint(-128, 128, (8, 512), generator=gen, dtype=torch.int32)
        unsigned = codes + 128
        a = codes @ v + v.sum(0, dtype=torch.int32) * 128
        self.assertTrue(a.equal(unsigned @ v))
        self.assertTrue(a.float().equal(unsigned.float() @ v.float()))
        self.assertLess(512 * 255 * 128, 2**24)
        self.assertLess(512 * 255 * 128 / 512.0, 65504.0)

    def test_threshold_switch(self):
        import torch

        import phase_policy as p

        orig = torch.arange(2 * 384).reshape(2, 384).bfloat16()
        center = SimpleNamespace(packed=orig.clone())
        for k in (*p.NAMES, "legacy"):
            p.apply(center, k)
            self.assertTrue(torch.equal(center.packed[0, :128], orig[0, :128]))
            self.assertTrue(torch.equal(center.packed[0, 256:], orig[0, 256:]))
            self.assertTrue(torch.equal(center.packed[1], orig[1]))
            self.assertEqual(
                center.packed[0, 128:256].view(torch.float16).tolist(),
                list(p.offsets(k)),
            )
        with self.assertRaises(AssertionError):
            p.verify(center, "rotate")

    def test_protected_layer_reference(self):
        import torch

        from contract import affine_input, guarded_reference, reference, score_reference

        rng = torch.Generator().manual_seed(6435)
        scale = torch.tensor([0.00072, 0.001])
        d = torch.randint(-30000, 30001, (2, 1536), generator=rng).float()
        v = torch.randint(-127, 128, (1536, 128), generator=rng).float()
        sv = torch.full((128,), 0.015625)
        ids = torch.tensor([8191, 8191])
        ok = torch.zeros(2, dtype=torch.bool)
        for wide in (True, False):
            x = score_reference(d, scale[:, None], wide)
            args = (x, d, scale, v, sv, ids, ok, ok, wide)
            regular, p = guarded_reference(*args)
            protected, p2 = guarded_reference(*args, float_inner=True)
            full = reference(
                x, v, sv, ids, unscaled=affine_input(d, scale, wide), first_pages=3
            )
            self.assertTrue(protected.equal(full) and p.equal(p2))
            self.assertFalse(regular.equal(protected))

    def test_guard_and_page_ownership(self):
        import torch

        from contract import reference

        torch.manual_seed(71)
        # ctx = three pages. The query is in the third page. Hidden keys of
        # that page must have no influence, even when their value signs flip.
        n = 1536
        x = torch.randn(3, n)
        idx = torch.tensor([0, 71, 510]) + 8192 - 512
        mask = torch.arange(n)[None, :] > n - 8192 + idx[:, None]
        x.masked_fill_(mask, -torch.inf)
        v = torch.randint(-127, 128, (n, 128)).float()
        sv = torch.full((128,), 0.015625)
        out = reference(x, v, sv, idx)
        for i in range(3):
            changed = v.clone()
            changed[mask[i]] *= -1.0
            check = reference(x[i : i + 1], changed, sv, idx[i : i + 1])
            self.assertTrue(torch.equal(out[i], check[0]))
        protected = reference(x, v, sv, idx, first_pages=3)
        self.assertGreater(float((protected - out).norm()), 0)
        # Two pages should both be on the FP16 path.
        a = reference(x[:, 512:], v[512:], sv, idx)
        b = reference(x[:, 512:], v[512:], sv, idx, first_pages=2)
        self.assertTrue(torch.equal(a, b))

    def test_phase_page_torch(self):
        import torch

        import phase_pages as p
        from contract import reference

        gen = torch.Generator().manual_seed(232335)
        original = torch.arange(768).reshape(2, 384).bfloat16()
        pages = 20
        z = torch.linspace(-6.0, 0.0, 16).repeat(32 * pages).reshape(1, -1)
        v = torch.randint(-127, 128, (512 * pages, 128), generator=gen).float()
        sv = torch.full((128,), 0.03125)
        e = (z.reshape(pages, 512).half() + 5.53125).float().exp().half()
        mass = (
            ((e[:, :128] + e[:, 128:256]) + (e[:, 256:384] + e[:, 384:])).float().sum(1)
            / 2
        ).half().float().sum() * 2
        for k in p.PAGED:
            c = SimpleNamespace(packed=original.clone())
            p.deploy({"thresholds": k, "threshold_sha256": p.fingerprint(k)}, "pv8", c)
            self.assertTrue(torch.equal(c.packed[:, :128], original[:, :128]))
            self.assertTrue(torch.equal(c.packed[1, 256:], original[1, 256:]))
            tables = torch.cat((c.packed[0, 128:], c.packed[1, 128:256])).view(
                torch.float16
            )
            weights = e.float()
            for i in range(1, pages - 1):
                base = ((5 * i) % 16 if k == "orbit" else (3 * i) % 8) * 16
                weights[i] = (
                    e[i] + tables[base : base + 128].repeat(4)
                ).float().floor().clamp(-128, 127) + 128
            partial = torch.bmm(weights[:, None, :], v.view(pages, 512, 128)).view(
                pages, 128
            )
            expected = (
                (partial / 512).half().float().sum(0)
                * (sv * (512 / 127))
                / (mass / 127)
            ).bfloat16()
            y = reference(z, v, sv, torch.tensor([8191]), thresholds=k)
            self.assertTrue(y[0].equal(expected.float()))

    def test_position_assignment(self):
        import torch

        import phase_policy
        from contract import reference

        # A fixed query with 16 distinct weights repeated across a whole page.
        # Permuting groups of 16 retains the same exact floating result.
        gen = torch.Generator().manual_seed(7205)
        width = 1536
        idx = torch.tensor([8191])
        values = torch.randint(-127, 128, (width, 128), generator=gen).float()
        logits = torch.linspace(-6.0, 0.0, 16).repeat(width // 16).reshape(1, width)
        scale = torch.full((128,), 0.03125)
        base = reference(logits, values, scale, idx, first_pages=3)
        old = reference(logits, values, scale, idx)
        for name in phase_policy.NAMES:
            fp = reference(logits, values, scale, idx, thresholds=name, first_pages=3)
            out = reference(logits, values, scale, idx, thresholds=name)
            self.assertTrue(base.equal(fp))
            self.assertEqual(out.equal(old), name == "legacy")
            # Compare with an explicit scalar accumulation for the middle page.
            e = torch.exp((logits[0, :16].half() + 5.53125).float()).half().repeat(32)
            offset = torch.tensor(
                phase_policy.offsets(name), dtype=torch.float16
            ).repeat(4)
            coef = (e + offset).float().floor().clamp(-128, 127) + 128
            coeff = torch.stack((e.float(), coef, e.float()))
            partial = torch.bmm(coeff[:, None, :], values.view(3, 512, 128)).view(
                3, 128
            )
            mass = (
                (((e[:128] + e[128:256]) + (e[256:384] + e[384:])).float().sum() / 2)
                .half()
                .float()
                * 2
            ) * 3
            expected = (
                (partial / 512.0).half().float().sum(0)
                * (scale * (512 / 127))
                / (mass / 127)
            ).bfloat16()
            self.assertTrue(out[0].equal(expected.float()))
        with self.assertRaises(ValueError):
            reference(logits, values, scale, idx, thresholds="invalid")

    def test_maximum_uniform_page_does_not_overflow(self):
        import torch

        from contract import reference

        logits = torch.zeros(1, 1536)
        idx = torch.tensor([8191])
        amps = torch.ones(1536, 128) * 127
        sv = torch.full((128,), 0.03125)
        y = reference(logits, amps, sv, idx)
        self.assertTrue(torch.isfinite(y).all())
        self.assertLess(float((y - 127 * sv).norm() / (127 * sv).norm()), 0.01)

    def test_fixpipe_handoff(self):
        import torch

        from contract import score_reference

        dot = (
            torch.tensor(
                [-132, -128, -2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5, 127.0, 130.0]
            )
            * 1024.0
        )
        step = torch.tensor([128**0.5 / 1024])
        self.assertTrue(
            score_reference(dot, step, False).equal(
                torch.tensor([-128, -128, -2, -2, 0, 0, 0, 2, 2, 127, 127.0])
            )
        )
        self.assertTrue(score_reference(dot, step, True).equal(dot / 1024))


if __name__ == "__main__":
    unittest.main()
