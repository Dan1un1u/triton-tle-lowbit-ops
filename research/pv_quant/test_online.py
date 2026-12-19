"""CPU-only arithmetic and audit tests for the T150 research harness."""

import json
import struct
import unittest
from collections import Counter
from pathlib import Path

if __package__:
    from .pv_policy import CONTEXTS, PLANS, POLICY, resolve
else:
    from pv_policy import CONTEXTS, PLANS, POLICY, resolve


def f32(x):
    return struct.pack("<f", x)


class TestOnlinePV(unittest.TestCase):
    def test_second_byte_signed_code(self):
        # Exact binary fractions exercise both signs, both ways to break a tie,
        # zero and the maximum. A binary32 ulp here is exactly one.
        offsets = {(j * 5 % 16) * 16 + 8 for j in range(128)}
        self.assertEqual(len(offsets), 16)
        for d in sorted(offsets):
            for m in range(256):
                for part in (0.0, 0.5, 1.0, 127.5, 128.0, 254.5, 255.0, 255.5):
                    x = min(255.0, m + part / 256)
                    byte = f32(12550144.0 + d + x * 256)[1]
                    signed = byte - 256 if byte >= 128 else byte
                    self.assertEqual(signed + 128, round(256 * x + d) // 256)

    def test_signed_debias_rounding(self):
        # Max integer inner sum is bounded by 128*127*120.
        for z in range(-1920, 1921):
            for t in (-513, -512, -511, 0, 511, 512, 513):
                a = z * 1024 + t
                self.assertEqual((a + 511 + ((a >> 10) & 1)) >> 10, round(a / 1024))

    def test_no_gap_or_duplicate_for_short_prefixes(self):
        for plan in set(PLANS.values()):
            for stop in range(256):
                mid = list(range(plan.prefix, stop - plan.suffix + 1))
                length = min(stop, plan.prefix + plan.suffix - 1)
                edge = [
                    j if j < plan.prefix else stop - length + j for j in range(length)
                ]
                self.assertEqual(sorted(mid + edge + [stop]), list(range(stop + 1)))
                self.assertTrue(all(x + 1 <= stop for x in mid))

    def test_dispatch(self):
        for key in POLICY:
            for n in CONTEXTS:
                self.assertEqual(len(POLICY[key][CONTEXTS.index(n)]), 48)
                self.assertTrue(
                    all(
                        resolve(key, l, n) in {*PLANS, "fast", "bfp"} for l in range(48)
                    )
                )
        for n in CONTEXTS:
            expected = (
                Counter({"damp4": 32, "fast": 16})
                if n <= 16384
                else Counter({"damp4": 42, "fast": 6})
            )
            self.assertEqual(
                Counter(resolve("shield", l, n) for l in range(48)), expected
            )
            expected = (
                Counter({"damp": 36, "fast": 12})
                if n <= 16384
                else Counter({"damp": 42, "damp16": 6})
            )
            self.assertEqual(
                Counter(resolve("reach", l, n) for l in range(48)), expected
            )
            for layer in range(48):
                self.assertEqual(
                    resolve("long", layer, n),
                    "fast" if n <= 16384 else resolve("reach", layer, n),
                )
        for args in (("x", 0, 8192), ("reach", 48, 16384), ("shield", 0, 4096)):
            with self.assertRaises(ValueError):
                resolve(*args)

    def test_relay_changes_only_fence(self):
        for a, b in (("long", "pilot"), ("early45", "pilot45")):
            for n in CONTEXTS:
                for layer in range(48):
                    old, new = resolve(a, layer, n), resolve(b, layer, n)
                    if old == "fast":
                        self.assertEqual(new, old)
                    else:
                        self.assertTrue(PLANS[new].alu_fence)
                        self.assertEqual(
                            PLANS[new]._replace(alu_fence=False), PLANS[old]
                        )
        for arm, count in (
            ("mid", 36),
            ("mid45", 36),
            ("wide", 42),
            ("wide45", 42),
            ("safe", 32),
        ):
            self.assertEqual(POLICY[arm][0], POLICY["long"][0])
            self.assertEqual(POLICY[arm][1].count("fast"), 48 - count)
        for layer in range(48):
            for n in (24576, 32768):
                control = PLANS[resolve("edges", layer, n)]
                mixed = PLANS[resolve("pilot", layer, n)]
                self.assertTrue(control.float_interior)
                self.assertEqual(
                    (control.prefix, control.suffix), (mixed.prefix, mixed.suffix)
                )

    def test_single_layer_experiment(self):
        delta = [
            (n, l)
            for n in CONTEXTS
            for l in range(48)
            if resolve("reach", l, n) != resolve("guard45", l, n)
        ]
        self.assertEqual(delta, [(24576, 45), (32768, 45)])
        self.assertEqual(
            delta,
            [
                (n, l)
                for n in CONTEXTS
                for l in range(48)
                if resolve("wide", l, n) != resolve("wide45", l, n)
            ],
        )
        self.assertTrue(all(resolve("wide45", l, n) == "fast" for n, l in delta))
        self.assertTrue(all(resolve("guard45", l, n) == "fast" for n, l in delta))

    def test_counterfactual_counts(self):
        if __package__:
            from .summarize_online import weighted_coverage
        else:
            from summarize_online import weighted_coverage
        c = weighted_coverage("reach")
        self.assertEqual(c["calls_per_rank"], 168)
        self.assertEqual(c["by_context"][32768]["total_tiles_per_kv_head"], 28736 * 48)
        self.assertAlmostEqual(
            c["by_context"][32768]["tile_fraction_pct"], 97.44, places=2
        )
        self.assertEqual(weighted_coverage("guarded")["calls_per_rank"], 0)
        self.assertEqual(weighted_coverage("edges")["int8_pct"], 0)
        self.assertEqual(weighted_coverage("pilot"), weighted_coverage("long"))

    def test_window_policy(self):
        # Errors on archive and source only were used to fix this list.
        for n in CONTEXTS:
            for layer in range(48):
                pick = resolve("select", layer, n)
                reserve = resolve("reserve", layer, n)
                start = resolve("wide45", layer, n)
                if n == 16384 and layer in (27, 34, 36, 37, 38, 39, 40, 41):
                    self.assertEqual(
                        (start, pick, reserve), ("relay", "relay16", "fast")
                    )
                elif n >= 24576 and layer in (22, 27, 34, 36, 37, 39):
                    self.assertEqual(
                        (start, pick, reserve), ("relay", "relay8", "relay16")
                    )
                else:
                    self.assertEqual((start, pick), (reserve, reserve))
        self.assertEqual(PLANS["relay8"]._replace(suffix=2), PLANS["relay"])
        self.assertEqual(PLANS["relay16"]._replace(suffix=2), PLANS["relay"])

    def test_paired_float_window(self):
        pairs = Counter()
        for context in CONTEXTS:
            for layer in range(48):
                x = resolve("select", layer, context)
                y = resolve("windowbf", layer, context)
                pairs[(x, y)] += 1
                if x == "fast":
                    self.assertEqual(y, x)
                    continue
                a, b = PLANS[x], PLANS[y]
                self.assertFalse(a.float_interior)
                self.assertTrue(b.float_interior)
                self.assertEqual((a.prefix, a.suffix), (b.prefix, b.suffix))
                self.assertEqual(a.phase, b.phase)
        self.assertEqual(
            pairs,
            {
                ("fast", "fast"): 56,
                ("relay", "win2"): 106,
                ("relay8", "win8"): 12,
                ("relay16", "win16"): 18,
            },
        )

    def test_paired_window_telemetry(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        if "windows" not in d.get("model", {}):
            self.skipTest("This artifact predates the control")
        matches = d["model"]["matched_pv"]
        self.assertEqual(matches["order_design"], "williams4")
        arms = matches["arms"]
        self.assertEqual(
            set(arms), {"frozen", "full_select", "full_fixed", "full_windowbf"}
        )
        self.assertEqual(d["pv_tile_coverage"]["windowbf"]["int8_pct"], 0)
        for arm in arms.values():
            self.assertEqual(len(arm["samples_s"]), 12)
        # Within the same engine the FP16 fallback layers must really
        # share the same binary. Independent processes may recompile.
        for rank, kernels in arms["full_select"]["kernel_hashes_by_rank"].items():
            for control in ("full_windowbf", "full_fixed"):
                others = arms[control]["kernel_hashes_by_rank"][rank]
                shared = {
                    key: val for key, val in kernels.items() if key.endswith("_fast")
                }
                self.assertEqual(len(shared), 4)
                for key, val in shared.items():
                    self.assertEqual(others[key.replace("full_select", control)], val)
        for key in ("full_select", "full_windowbf", "full_fixed"):
            hits = arms[key]["physical_calls_per_rank"]
            for n in CONTEXTS:
                expected = Counter(resolve(key[5:], layer, n) for layer in range(48))
                self.assertEqual({k: hits.get(f"{k}_{n}") for k in expected}, expected)
        self.assertEqual(d["paired_interior"]["all"]["total"], 1536)
        self.assertEqual(d["paired_interior"]["all"]["changed"], 1088)
        for n in (*map(str, CONTEXTS), "all"):
            row = d["paired_interior"][n]
            self.assertLessEqual(row["better"] + row["worse"], row["changed"])
            for key in ("select", "windowbf"):
                v = d["pooled"][key]
                block = v["overall"] if n == "all" else v["by_context"][n]
                self.assertAlmostEqual(
                    row["pooled_pct"][key], block["all_float"]["pooled_pct"], places=5
                )
        for x in d["boundary"]["matched_pv"]:
            if not x["stress"]:
                for key in ("select", "windowbf"):
                    counts = Counter(resolve(key, layer, 32768) for layer in range(48))
                    counts["fixed"] = counts.pop("fast")
                    self.assertEqual(x["policy_replay"][key]["hits"], counts)

    def test_window_report(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        if "windows" not in d.get("model", {}):
            self.skipTest("This artifact predates the independent window comparison")
        m = d["model"]["windows"]
        self.assertEqual(m["order_design"], "williams4")
        for k in ("full_wide45", "full_select", "full_reserve"):
            q = m["arms"][k]
            self.assertEqual(len(q["samples_s"]), 12)
            self.assertEqual(set(q["verified_layer_names_per_rank"].values()), {48})
            self.assertEqual(q["physical_calls_per_rank"]["fast_32768"], 1)
            self.assertEqual(
                q["physical_calls_per_rank"]["fast_16384"],
                14 if k == "full_reserve" else 6,
            )
            self.assertEqual(sum(q["physical_calls_per_rank"].values()), 192)
        if "window_test" in d["retrieval_summary"]:
            row = d["retrieval_summary"]["window_test"]
            for k in ("full_wide45", "full_select", "full_reserve"):
                for ref, c in row["contrasts"][k].items():
                    self.assertIn(ref, ("frozen", "full_wide45", "bf16"))
                    self.assertEqual(row[k]["n"], 96)
                    self.assertEqual(row[k]["targets"], 768)
                    diff = row[k]["ordered"] - row[ref]["ordered"]
                    self.assertEqual(diff, c["improved_values"] - c["lost_values"])
                    self.assertAlmostEqual(diff / 768, c["ordered_delta"]["mean_delta"])
                    self.assertAlmostEqual(
                        (row[k]["exact"] - row[ref]["exact"]) / 96,
                        c["exact_delta"]["mean_delta"],
                    )

    def test_window_recheck(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        if "windows" not in d.get("model", {}):
            self.skipTest("This artifact predates the expanded-window study")
        for name in ("select", "reserve"):
            stats = d["selection_audit"][name]
            for group, count in (
                ("combined", 1536),
                ("calibration", 768),
                ("holdout", 768),
            ):
                audit = stats[group]["all"]
                self.assertEqual(audit["n"], count)
                self.assertEqual(audit["changed_paths"], count // 96 * 10)
                self.assertEqual(
                    audit["changed_paths"], audit["fewer_errors"] + audit["more_errors"]
                )
            live = d["verify"]["live" + name]
            self.assertEqual(live["live_output_hash_matches"], 384)
            self.assertEqual(live["overall"]["count"], 384)
            self.assertLess(live["overall"]["all_impl"]["max_pct"], 1)
            self.assertEqual(
                d["diagnostic"]["windows24"]["summary"]["full_" + name]["steps"], 3072
            )
        rec = d["retrieval_recheck"]
        self.assertEqual(rec["unique_requests"], 216)
        self.assertEqual(
            120 - rec["identical_frozen_output"], len(rec["frozen_changed_cases"])
        )
        self.assertLessEqual(
            rec["identical_frozen_output"], rec["identical_frozen_score"]
        )
        self.assertLessEqual(rec["identical_frozen_score"], 120)
        g = rec["groups"]
        self.assertEqual(g["unique216"]["targets"], 1728)
        for name, block in g.items():
            self.assertEqual(block["targets"], block["n"] * 8, name)
            for arm in ("bf16", "frozen", "full_wide45", "full_select"):
                a = block[arm]
                self.assertEqual(a["ordered"], sum(a["by_format"]))
                self.assertEqual(a["ordered"], sum(a["by_position"]))
                self.assertGreaterEqual(a["unordered"], a["ordered"])
                if arm == "full_select":
                    continue
                paired = block["paired"][arm]
                diff = block["full_select"]["ordered"] - a["ordered"]
                self.assertEqual(diff, paired["recovered"] - paired["lost"])
                self.assertAlmostEqual(
                    diff / block["targets"], paired["ordered_delta"]["mean_delta"]
                )
        for arm in ("bf16", "frozen", "full_wide45", "full_select"):
            for metric in ("ordered", "unordered", "exact"):
                self.assertEqual(
                    g["earlier120"][arm][metric] + g["new96"][arm][metric],
                    g["unique216"][arm][metric],
                )
                self.assertEqual(
                    d["retrieval_summary"]["window_test"][arm][metric],
                    g["new96"][arm][metric],
                )
                self.assertEqual(
                    g["first24"][arm][metric] + g["both96"][arm][metric],
                    g["unique216"][arm][metric],
                )
        answers = [
            sample
            for i in (4, 5, 6)
            for sample in d["recall"][f"probe{i}"]["generations"][
                "full_select"
            ].values()
        ]
        self.assertEqual(len(answers), 96)
        ordered = sum(
            sum(a == b for a, b in zip(x["gold"], x["predicted"])) for x in answers
        )
        self.assertEqual(ordered, g["new96"]["full_select"]["ordered"])

    def test_retrieval_control_accounting(self):
        if __package__:
            from .summarize_online import retrieval_window_controls
        else:
            from summarize_online import retrieval_window_controls
        signature = ["test-input", ["000001"] * 8, list(range(8))]
        orig = {
            "start": 0,
            "inputs": {0: signature},
            "generations": {"frozen": {0: {}}},
        }
        ctrl = {
            "start": 0,
            "inputs": {0: signature},
            "generations": {
                name: {0: {}} for name in ("full_windowbf", "full_reserve", "frozen")
            },
        }
        result = retrieval_window_controls({"a": orig}, {}, {"b": ctrl})
        self.assertEqual(result, {"complete": False, "captured": 1})
        with self.assertRaises(AssertionError):
            retrieval_window_controls({"a": orig}, {}, {"b": ctrl, "duplicate": ctrl})
        with self.assertRaises(AssertionError):
            retrieval_window_controls(
                {"a": orig},
                {},
                {"b": {**ctrl, "inputs": {0: ["wrong-input", *signature[1:]]}}},
            )
        with self.assertRaises(AssertionError):
            retrieval_window_controls(
                {"a": orig},
                {},
                {
                    "b": {
                        **ctrl,
                        "generations": {
                            k: v
                            for k, v in ctrl["generations"].items()
                            if k != "frozen"
                        },
                    }
                },
            )

    def test_matched_retrieval_report(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        if "matched_recall" not in d:
            self.skipTest("The artifact predates the generation controls")
        x = d["retrieval_control"]
        self.assertTrue(x["complete"])
        self.assertEqual(x["captured"], 216)
        self.assertTrue(
            set(x["changed_frozen_score"]) <= set(x["changed_frozen_output"])
        )
        self.assertEqual(len(d["matched_recall"]), 7)
        groups = x["groups"]
        for k, g in groups.items():
            self.assertEqual(g["targets"], 8 * g["requests"])
            self.assertEqual(sum(g["hit_patterns"].values()), g["targets"])
            self.assertEqual(len(g["arms"]), 6)
            self.assertEqual(len(g["contrasts"]), 5)
            for arm, v in g["arms"].items():
                self.assertEqual(v["ordered"], sum(v["by_format"]))
                self.assertEqual(v["ordered"], sum(v["by_position"]))
                self.assertLessEqual(v["ordered"], v["unordered"])
                if arm in ("full_select", "full_wide45", "bf16") or (
                    arm == "frozen" and not x["changed_frozen_output"]
                ):
                    initial = d["retrieval_recheck"]["groups"][k][arm]
                    for metric in (
                        "ordered",
                        "exact",
                        "unordered",
                        "by_position",
                        "by_format",
                    ):
                        self.assertEqual(v[metric], initial[metric])
            for idx, key in enumerate(("frozen", "full_windowbf", "full_select")):
                self.assertEqual(
                    sum(v for mask, v in g["hit_patterns"].items() if mask[idx] == "1"),
                    g["arms"][key]["ordered"],
                )
            for pair, values in g["contrasts"].items():
                lhs, rhs = pair.split("_vs_")
                delta = g["arms"][lhs]["ordered"] - g["arms"][rhs]["ordered"]
                self.assertEqual(delta, values["recovered"] - values["lost"])
                self.assertAlmostEqual(
                    delta / g["targets"], values["ordered_delta"]["mean_delta"]
                )
                self.assertEqual(values["ordered_delta"]["n"], g["requests"])
        for key, row in groups["unique216"]["arms"].items():
            for field in ("ordered", "unordered", "exact"):
                self.assertEqual(
                    row[field],
                    sum(groups[k]["arms"][key][field] for k in ("earlier120", "new96")),
                )
        self.assertEqual(
            groups["new96"]["arms"]["full_reserve"]["ordered"],
            d["retrieval_summary"]["window_test"]["full_reserve"]["ordered"],
        )

    def test_recall_parser(self):
        if __package__:
            from .recall import score
        else:
            from recall import score

        class Tokenizer:
            eos_token_id = 19

            def decode(self, values, skip_special_tokens=True):
                return " ".join(str(100000 + x) for x in values)

        tok = Tokenizer()
        keys = [str(i + 100000) for i in range(8)]
        result = score(tok, list(range(8)) + [19] * 120, keys, list(range(8)))
        self.assertTrue(result["exact"])
        bad = score(tok, [1, 0, 2, 3, 4, 5, 6, 7, 19] + [8] * 119, keys, list(range(8)))
        self.assertFalse(bad["exact"])
        self.assertEqual((bad["correct"], bad["retrieved"]), (6, 8))
        extra = score(tok, list(range(9)) + [19] * 119, keys, list(range(8)))
        self.assertFalse(extra["exact"])

    def test_prompt_bootstrap(self):
        if __package__:
            from .summarize_online import paired_distribution
        else:
            from summarize_online import paired_distribution
        dt = paired_distribution([1, 2, 3], [2, 3, 4])
        self.assertEqual(dt["n"], 3)
        self.assertEqual(dt["prompt_bootstrap_95"], [-1, -1])

    def test_cross_checks(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        for k in ("pilot", "wide", "wide45"):
            g = d["pooled"][k]
            self.assertEqual(g["overall"]["count"], 1536)
            self.assertEqual(g["by_context"]["8192"]["bitwise_equal_to_frozen"], 384)
            for n in ("24576", "32768"):
                self.assertLess(
                    g["by_context"][n]["all_float"]["pooled_pct"],
                    g["by_context"][n]["bf_float"]["pooled_pct"],
                )
            self.assertEqual(d["verify"]["live" + k]["live_output_hash_matches"], 384)
            cpu = d["cpu_spot"][k]
            self.assertEqual(cpu["overall"]["positions"], 18 * 384)
            self.assertLess(cpu["overall"]["impl"]["max_pct"], 1.0)
            self.assertTrue(70 < d["pv_tile_coverage"][k]["int8_pct"] < 90)
        timing = d["model"]["controlled"]["arms"]
        for k in ("full_pilot", "full_wide", "full_wide45"):
            self.assertEqual(
                timing[k]["verified_layer_names_per_rank"],
                {str(n): 48 for n in CONTEXTS},
            )
            self.assertEqual(len(timing[k]["samples_s"]), 10)
            self.assertEqual(
                timing[k]["pairwise_savings"]["full_edges"]["prefill_s"]["wins"], 10
            )
        control = d["model"]["balanced"]
        self.assertEqual(control["order_design"], "williams4")
        b = d["model"]["bf16_paired"]["arms"]["bf16"]["median_s"]
        for name, count in (("controlled", 10), ("balanced", 12)):
            g = d["model"][name]["arms"]["full_wide45"]
            self.assertEqual(len(g["samples_s"]), count)
            self.assertTrue(
                all(
                    1.5 * x[0] < b["prefill_s"] and 1.5 * x[2] < b["wall_s"]
                    for x in g["samples_s"]
                )
            )
            self.assertEqual(g["physical_calls_per_rank"]["fast_32768"], 1)
            self.assertEqual(g["physical_calls_per_rank"]["fast_24576"], 1)
            self.assertEqual(g["physical_calls_per_rank"]["relay_16384"], 42)
        # The INT8 physical objects match in both independent engine starts.
        c = timing["full_wide45"]["kernel_hashes_by_rank"]
        b = control["arms"]["full_wide45"]["kernel_hashes_by_rank"]
        for rank in ("0", "1"):
            for name, sha in c[rank].items():
                if name.endswith(("_relay", "_relay16")):
                    self.assertEqual(sha, b[rank][name])
        for k in ("combined8", "combined24"):
            ref = d["diagnostic"][k]
            self.assertEqual(ref["summary"]["frozen"], ref["summary"]["repeat"])
            self.assertEqual(
                ref["summary"]["full_wide45"]["steps"],
                1024 if k == "combined8" else 3072,
            )
        self.assertEqual(
            d["recall"]["trials"]["inputs"], d["recall"]["official"]["inputs"]
        )
        self.assertEqual(
            d["recall"]["trials"]["summary"]["full_wide45"]["expected_values"], 192
        )
        # A single discrepant layer would invalidate the live replay, even with
        # a passing pooled relative L2.
        if __package__:
            from .summarize_online import verify
        else:
            from summarize_online import verify
        rows = [
            {
                "n": 8192,
                "r": r,
                "l": i,
                "arm": "pilot",
                "all_impl": [0.0],
                "live_hash_matched": True,
            }
            for r in range(2)
            for i in range(48)
        ]
        rows[-1]["live_hash_matched"] = False
        with self.assertRaises(AssertionError):
            verify(rows)

    def test_independent_retrieval(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        rec = d["recall"]
        if "check1" not in rec:
            self.skipTest("This artifact predates the extra retrieval suite")
        seen = set()
        for start, a, b in [
            (0, "official", "trials"),
            (24, "bf1", "check1"),
            (56, "bf2", "check2"),
            (88, "bf3", "check3"),
        ]:
            self.assertEqual((rec[a]["start"], rec[b]["start"]), (start, start))
            self.assertEqual(rec[a]["inputs"], rec[b]["inputs"])
            self.assertEqual(len(rec[b]["inputs"]), 32 if start else 24)
            for digest, expected, positions in rec[a]["inputs"].values():
                self.assertNotIn(digest, seen)
                self.assertEqual(len(set(expected)), 8)
                self.assertEqual(sorted(p // 4096 for p in positions), list(range(8)))
                seen.add(digest)
        self.assertEqual(len(seen), 120)
        for name, n in [("independent", 96), ("all", 120)]:
            x = d["retrieval_summary"][name]
            for arm in ("bf16", "frozen", "full_wide45"):
                a = x[arm]
                self.assertEqual((a["n"], a["targets"]), (n, 8 * n))
                self.assertEqual(a["ordered"], sum(a["count_by_position"]))
                self.assertEqual(
                    a["ordered"],
                    sum(t[arm]["ordered"] for t in x["by_template"].values()),
                )
                self.assertGreaterEqual(a["unordered"], a["ordered"])
            for ref in ("frozen", "bf16"):
                c = x["paired"][ref]
                u = c["ordered_delta"]
                diff = x["full_wide45"]["ordered"] - x[ref]["ordered"]
                self.assertEqual(diff, c["improved_values"] - c["lost_values"])
                self.assertAlmostEqual(diff / (8 * n), u["mean_delta"])
                self.assertEqual(u["larger"] + u["smaller"] + u["equal"], n)

    def test_grouping_matches_layer_audit(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.exists():
            self.skipTest("No consolidated artifact yet")
        d = json.loads(path.read_text(encoding="utf-8"))
        for k in ("pilot", "wide", "wide45"):
            for n in CONTEXTS:
                row = d["pooled"][k]["by_context"][str(n)]
                a = d["distribution_audit"][k][str(n)]["all_layers"]
                self.assertEqual(a["n"], row["count"])
                self.assertEqual(a["lower"], row["lower_error_than_frozen"])
                self.assertAlmostEqual(
                    a["candidate"]["pooled_pct"],
                    row["all_float"]["pooled_pct"],
                    places=5,
                )
                self.assertAlmostEqual(
                    a["frozen"]["pooled_pct"], row["bf_float"]["pooled_pct"], places=5
                )

    def test_published_grids(self):
        path = Path(__file__).with_name("online_results.json")
        if not path.is_file():
            self.skipTest("No consolidated artifact yet")
        report = json.loads(path.read_text(encoding="utf-8"))
        for x in report["verify"].values():
            self.assertLess(x["overall"]["all_impl"]["max_pct"], 1)
            self.assertEqual(x["overall"]["count"], 96 * len(x["by_context"]))
        for row in report["model"].values():
            self.assertEqual(row["graph"], "FULL_DECODE_ONLY")
            for key, data in row["arms"].items():
                if key.startswith("full_"):
                    self.assertEqual(
                        data["calls_per_rank"], {str(n): 48 for n in CONTEXTS}
                    )
                    self.assertEqual(sum(data["physical_calls_per_rank"].values()), 192)


if __name__ == "__main__":
    unittest.main()
