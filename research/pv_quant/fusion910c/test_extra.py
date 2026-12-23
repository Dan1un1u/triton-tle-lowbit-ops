"""Unit tests for reserved input selection and arithmetic probes (no accelerator)."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_unseen  # noqa: E402
import campaign  # noqa: E402
import confirm_gate  # noqa: E402
import floors  # noqa: E402
import measure_vector  # noqa: E402
import gate_evidence  # noqa: E402
import gate_live  # noqa: E402
import gate_variants  # noqa: E402
import release_p  # noqa: E402
import overlap_audit  # noqa: E402
import placement  # noqa: E402
import mass_live  # noqa: E402
import stripe_gap  # noqa: E402
import upper_mass  # noqa: E402
import reserved  # noqa: E402
import tasks  # noqa: E402


class Extend(unittest.TestCase):
    def test_lookup_batches_require_fresh_whole_questions(self):
        from lookup_choices import add_batch, LABELS
        merged = {name: {} for name in ("native", *LABELS)}
        batch = {k: dict.fromkeys(range(216)) for k in merged}
        add_batch(merged, batch)
        with self.assertRaises(AssertionError):
            add_batch(merged, batch)
        shifted = {k: dict.fromkeys(range(216, 432)) for k in merged}
        shifted["bound9"].pop(293)
        with self.assertRaises(AssertionError):
            add_batch(merged, shifted)
        self.assertEqual([len(g) for g in merged.values()], [216] * 3)

    def test_retrieval_uses_the_qa_terminal_marker_and_expected_rows(self):
        from policy_repeat import check_answers
        raw = dict(completed=False, retrieval_completed=True, samples=[],
                   retrieval=[{}, {}, {}], pv={})
        jobs = ["fresh:1:0:1", "fresh:2:0:2"]
        check_answers(raw, jobs)
        for change in (dict(completed=True, retrieval_completed=False),
                       dict(retrieval=[{}]), dict(samples=[{}]),
                       dict(pv={"trajectory_capture": True})):
            with self.assertRaises(AssertionError):
                check_answers(dict(raw, **change), jobs)

    def test_large_mass_pair_gets_its_own_launcher_timeout(self):
        from unittest.mock import Mock
        m = Mock()
        mass_live.paired_timeout(m, HERE, False)
        m.replace_once.assert_not_called()
        mass_live.paired_timeout(m, HERE, True)
        m.replace_once.assert_called_once_with(
            HERE / "run.sh", "20s 1000s docker run", "20s 2400s docker run"
        )

    def test_output_agreement_uses_complete_sequences(self):
        from policy_repeat import agree
        a, b = {"a": "s", "b": "t"}, {"a": "s", "b": "z"}
        good = {"a": {"correct": 1}, "b": {"correct": 0}}
        self.assertEqual(agree(a, b, good, good), dict(n=2, changed_tokens=1, changed_correctness=0))
        with self.assertRaises(AssertionError):
            agree(a, b, good, {**good, "a": {"correct": 0}})
        with self.assertRaises(AssertionError):
            agree(a, {"b": "z"}, good, good)

    def test_shared_pilot_is_not_an_independent_trial(self):
        groups = {kind: {"native": {f"{kind}-{i}": i for i in range(18)}}
                  for kind in confirm_gate.MAIN}
        pilot = {f"{kind}-{i}" for kind in groups for i in range(16)}
        rest = confirm_gate.remove_pilot(groups, pilot)
        self.assertTrue(all(len(g["native"]) == 2 for g in rest.values()))
        self.assertEqual(len(groups["long"]["native"]), 18)
        for other in ("records-16", "unrelated"):
            with self.assertRaises(AssertionError):
                confirm_gate.remove_pilot(groups, pilot - {"long-0"} | {other})

    def test_extra_orbit_uses_exactly_the_prespecified_controls(self):
        import bridge
        import confirm_policy

        path = HERE / "evidence" / "fresh1024.json"
        if not path.exists():
            self.skipTest("Needs the original independent question pair")
        old = json.loads(path.read_bytes())
        paired = json.loads(path.read_bytes())
        paired["signature"] = bridge.BOUND9
        paired["exact"]["bound9"] = dict(old["exact"]["bound"])
        confirm_policy.verify_anchor(old, paired)
        name = next(iter(old["sources"]))
        paired["sources"][name]["n-hotpot"] = "0" * 64
        with self.assertRaises(AssertionError):
            confirm_policy.verify_anchor(old, paired)

    def test_peak_pipeline_has_complete_numerical_evidence(self):
        import stream_probe
        path = HERE / "evidence" / "six-stream.json"
        if not path.exists():
            self.skipTest("Needs the same-die stream comparison")
        a = json.loads(path.read_bytes())
        self.assertEqual(stream_probe.summarize(a), a["paired"])
        a["groups"]["peak"]["checks"][1]["dual_peak4"] += 1
        with self.assertRaises(AssertionError):
            stream_probe.verify(a)

    def test_fixed_rows_and_two_slots_are_fully_covered(self):
        rows = 32768
        restored = set()
        reduced = set()
        for core in range(48):
            start = core * 688
            n = min(688, rows - start)
            self.assertIn(n, (688, 432))
            for width in (2, 4):
                chunks = n // width
                self.assertEqual(n % (2 * width), 0)
                for slot in range(2):
                    sequence = list(range(slot, chunks, 2))
                    self.assertEqual([i + 2 for i in sequence[:-1]], sequence[1:])
            self.assertEqual((n * 8) % 64, 0)
            self.assertLessEqual(n * 2 // 8, 255)
            self.assertLessEqual(49152 + n * 2 * 32 * 2, 192 * 1024)
            restored.update(range(start, start + n))
            for shard in range(4):
                a = 8 * start + shard * 2 * n
                reduced.update(range(a, a + 2 * n))
        self.assertEqual(restored, set(range(rows)))
        self.assertEqual(reduced, set(range(8 * rows)))

    def test_trace_fails_for_incomplete_graph(self):
        from check_fusion import trace_summary
        path = HERE / "evidence" / "finalTrace6.json"
        if not path.exists():
            self.skipTest("Needs the full calibrated graph trace")
        trace = json.loads(path.read_bytes())
        ms, part = trace_summary(trace)
        self.assertTrue(0 < ms < 1500 and 0 < part < 100)
        trace["ranks"][1]["prefill"]["calls"]["24576"] -= 1
        with self.assertRaises(AssertionError):
            trace_summary(trace)

    def test_trajectory_pins_the_served_policy_and_host_pair(self):
        import bridge
        import trajectory
        from tempfile import TemporaryDirectory
        from risk_map import TAIL9

        source = HERE / "evidence" / "uabi3fwd.json"
        if not source.exists():
            self.skipTest("Needs an ABI configuration")
        cfg = dict(json.loads(source.read_bytes())["config"], binding=bridge.PINS)
        variant = dict(cfg, orbit=TAIL9)
        row = dict(guard=dict(calls=[144, 144], graph_replays=127), dataset="long",
                   block=2, index=12, host_proof=[[0, 127, 127], [1, 127, 127]],
                   input_token_sha256="a" * 64)
        raw = dict(physical_board=7, retrieval_completed=True, retrieval=[row],
                   pv=dict(trajectory_capture=True, verified_host="sample"), sig=variant)
        with TemporaryDirectory() as td:
            here = Path(td)
            (here / "c8-result.json").write_text(json.dumps(raw))
            ordinary = here / "ordinary.json"
            with patch.object(trajectory, "check_cfg"), patch.object(
                bridge, "check_report"
            ), patch.object(trajectory, "signature", side_effect=lambda z: z["sig"]):
                for plan, pair in ((cfg, "sample"), (variant, "unrelated"), (variant, "sample")):
                    ordinary.write_text(json.dumps(dict(raw, sig=plan, pv=dict(verified_host=pair))))
                    if (plan, pair) == (variant, "sample"):
                        _, proof = trajectory.verified(here, ordinary)
                        self.assertEqual(proof["signature"], bridge.BOUND9)
                        self.assertTrue(proof["tokens_identical"])
                    else:
                        with self.assertRaises(AssertionError):
                            trajectory.verified(here, ordinary)

    def test_served_state_capture_is_diagnostic_only(self):
        import trajectory
        from tempfile import TemporaryDirectory

        class PatchOne:
            @staticmethod
            def replace_once(path, old, new):
                text = path.read_text("utf-8")
                assert text.count(old) == 1
                path.write_text(text.replace(old, new), "utf-8")

        with TemporaryDirectory() as folder:
            stage = Path(folder)
            worker = stage / "live_probe.py"
            worker.write_bytes(
                (HERE.parent / "protected910c" / "live_probe.py").read_bytes()
            )
            bench = stage / "benchmark.py"
            bench.write_text(
                "                enable(engine,'flagos_select_pv',mode)", "utf-8"
            )
            cfg = dict(qa_modes=["guard"], task_pack={"count": 1})
            with patch.object(trajectory.bridge, "check_config") as validate:
                trajectory.install(PatchOne, stage, bench, cfg)
                validate.assert_called_once_with(cfg)
            self.assertTrue(cfg["trajectory_capture"])
            code = worker.read_text("utf-8")
            compile(code, str(worker), "exec")
            self.assertIn('MODE == "shadow" or FLOW_ACTIVE', code)
            self.assertIn('mode="guard"', code)
            self.assertIn("'flow-guard'", bench.read_text("utf-8"))
            with self.assertRaises(AssertionError):
                trajectory.install(
                    PatchOne, stage, bench, dict(cfg, qa_modes=["frozen", "guard"])
                )

    def test_join_requires_matching_questions_and_counts_both_orders(self):
        from timed_quality import compare_ids, SETS

        qa = {(ds, k): str(k) for ds in SETS for k in (1, 2)}
        timed = dict(forward=qa.copy(), reverse=qa.copy())
        timed["reverse"][("records", 1)] = "other"
        counts = compare_ids(qa, timed, list(qa))
        self.assertEqual(counts["records"], dict(n=2, forward=2, reverse=1, both=1))
        del timed["forward"][("long", 2)]
        with self.assertRaises(AssertionError):
            compare_ids(qa, timed, list(qa))

    def test_direct_checks_only_on_the_expected_probes(self):
        from study import direct_precheck

        fields = dict.fromkeys(
            (
                "reduction route_range projected mass_panels host_grid fia gate_probe "
                "localize io_pair parts_shadow workload trace_only witness observe_segments "
                "free part check_tokens route_test route_pinned route_fast"
            ).split(),
            False,
        )
        fields.update(
            gate_math=["div"],
            kv="static",
            token_writer=True,
            value_writer=True,
            slots=True,
            fp16_scores=True,
            arms="both",
        )
        for setup in [
            dict(part=[1], arms="guard", check_tokens=True),
            dict(route_test=True, route_pinned=True, route_fast=True, free=True),
        ]:
            base = dict(fields, **setup)
            self.assertTrue(direct_precheck(SimpleNamespace(**base)))
            for disabled in [
                dict(gate_math=["stock"]),
                dict(fia=True),
                dict(kv="original"),
                dict(token_writer=False),
                dict(route_range=True),
            ]:
                self.assertFalse(
                    direct_precheck(SimpleNamespace(**dict(base, **disabled)))
                )

    def test_fixpipe_exponent_handoff(self):
        import math
        import struct
        import shared_fix

        def as_half(x):
            return struct.unpack("e", struct.pack("e", x))[0]

        # INT8 x INT8, 128 columns. Include both limits and half-way cases.
        for dot in (0, 1, -1, 2049, 4099, 65535, -1000001, 128 * 128 * 128):
            self.assertEqual(as_half(dot / 64), 8 * as_half(dot / 512))
        for scale in (2.0**-11, 0.0003, 0.09, 2.5):
            c = scale * 64 / math.sqrt(128)
            self.assertEqual(as_half(c * 8), as_half(c) * 8)
        # Do not claim unconditional bit equality if the coefficient is subnormal.
        self.assertNotEqual(as_half(2**-26 * 8), as_half(2**-26) * 8)
        self.assertEqual(len(set(shared_fix.NAMES)), 6)
        self.assertEqual(shared_fix.CASES[0], "limit68")
        with self.assertRaises(AssertionError):
            shared_fix.constants("", "", keep=False)

    def test_long_batch_paths_follow_the_campaign(self):
        from shadow_stats import campaign_tags

        self.assertEqual(
            campaign_tags("plain4", ["long"]), ["plain4-long0", "plain4-long1"]
        )
        for bad in (["missing"], ["long", "long"], []):
            with self.assertRaises(ValueError):
                campaign_tags("plain4", bad)
        self.assertEqual(len(campaign_tags("x", None)), len(list(campaign.parts())))

    def test_orbit_selection(self):
        import risk_map

        data = json.loads((HERE / "evidence/risk6.json").read_bytes())
        self.assertEqual(risk_map.protect(data), risk_map.TAIL9)
        control = json.loads((HERE / "evidence/proofDiv3.json").read_bytes())["config"]
        gate_evidence.check_policy({"pv": {}}, dict(control, orbit=risk_map.TAIL9))
        with self.assertRaises(AssertionError):
            gate_evidence.check_policy(
                {"pv": {}}, dict(control, orbit=risk_map.TAIL9[:-1])
            )

    def test_no_repeat(self):
        rows = [("c", "C"), ("a", "A"), ("a2", "a"), ("d", "D"), ("e", "d")]
        picked, n = build_unseen.unused(
            rows, [("a", "A")], 2, lambda x: x[0], str.lower
        )
        self.assertEqual((picked, n), ([("c", "C"), ("d", "D")], 2))
        with self.assertRaises(AssertionError):
            build_unseen.unused(rows, rows, 1, lambda x: x[0], str.lower)

    def test_counts(self):
        with patch.dict(campaign.SETS):
            reserved.subset()
            groups = list(campaign.parts())
            self.assertEqual(len(groups), 4)
            indices = [int(s.split(":")[1]) for _, _, g in groups for s in g]
            self.assertEqual(indices, list(range(11)))
            sizes = [sum(int(s.split(":")[-1]) for s in g) for _, _, g in groups]
            self.assertEqual(sizes, [180, 192, 192, 128])
            self.assertEqual(sum(sizes), 692)

    def test_pins(self):
        self.assertEqual(
            [build_unseen.FIRST, build_unseen.SECOND],
            [tasks.MANIFESTS[k][2] for k in ("old", "fresh")],
        )
        self.assertNotIn(tasks.RESERVED, [build_unseen.FIRST, build_unseen.SECOND])
        with patch("tasks.trusted", side_effect=ValueError("test")) as source:
            with self.assertRaisesRegex(ValueError, "test"):
                tasks.select(Path("reserved692"), [("fresh", 1, 0, 1)])
            self.assertEqual(source.call_count, 1)
            self.assertEqual(source.call_args.args[-1], tasks.RESERVED)

    def test_gate_evidence(self):
        path = HERE / "evidence/gate7.json"
        host = SimpleNamespace(digest=lambda p: sha256(p.read_bytes()).hexdigest())
        report = json.loads(path.read_bytes())
        self.assertEqual(gate_live.read_evidence(path, "div", host), report["source"])
        summary = gate_evidence.check(report["records"])
        self.assertEqual(summary, report["summary"])
        self.assertEqual(summary["div"]["total_rows"], 24 * 262144)
        self.assertLess(summary["div"]["bad_rows"], summary["stock"]["bad_rows"])
        self.assertLess(summary["div"]["median_us"], summary["newton"]["median_us"])
        report["records"][0]["arms"]["div"]["object"] = gate_live.STOCK
        with self.assertRaises(AssertionError):
            gate_evidence.check(report["records"])

    def test_predeclared_variant(self):
        plan = json.loads((HERE / "evidence/release6.json").read_bytes())["groups"][
            reserved.DEFAULT
        ]["config"]
        plan["swiglu"] = dict(
            variant="div",
            original=gate_live.STOCK,
            binary=gate_live.OBJECTS["div"],
            adapter="9fa899b8b276a9e80c20e78fd0b41e4965788efd05547ce650e85aced9e0fc15",
        )
        self.assertEqual(
            sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()[:16],
            reserved.DIVISION,
        )

    def test_confirm_selection(self):
        base = json.loads((HERE / "evidence/release6.json").read_bytes())["groups"][
            reserved.DEFAULT
        ]["config"]
        direct = dict(
            base,
            swiglu=dict(
                original=gate_live.STOCK,
                binary=gate_live.OBJECTS["div"],
                variant="div",
                adapter="9fa899b8b276a9e80c20e78fd0b41e4965788efd05547ce650e85aced9e0fc15",
            ),
        )
        ordered = dict(direct, reduction=["scaled", {"fast": True}, False])
        expected = {
            confirm_gate.tag(a): dict(config=a) for a in (base, direct, ordered)
        }
        specs = dict(
            projected=dict(base, scales=[confirm_gate.KEY, confirm_gate.PROJECTED]),
            precise=direct,
            ordered=ordered,
        )
        got = confirm_gate.verify_configs(specs, expected)
        self.assertEqual(got["precise"], reserved.DIVISION)
        self.assertEqual(got["a_table"], reserved.DEFAULT)
        for change in (
            dict(precise=base),
            dict(ordered=dict(ordered, reduction=["scaled", {}, False])),
        ):
            with self.assertRaises(AssertionError):
                confirm_gate.verify_configs({**specs, **change}, expected)

    def test_layout_diagnostics(self):
        for op in ("vadd", "vmax"):
            for stride in (128, 8192):
                marker = f"        {op}(a, x, x + {stride},"
                self.assertEqual(floors.paired_reduction(marker, op), 0)
                with self.assertRaises(AssertionError):
                    floors.paired_reduction(marker + marker, op)
        with self.assertRaises(AssertionError):
            floors.paired_reduction("untested", "vmax")

    def test_sample_coverage(self):
        data = dict(
            same_bits=True,
            same_mask=True,
            durations=[[3] * 14 + [i % 2] for i in range(2112)],
        )
        result = measure_vector.summary(data)
        self.assertEqual(result["empty_zero"], 1056)
        self.assertEqual(result["adjusted"]["previous_pv"], 2.5)
        for invalid in ([0] * 14 + [1], [-1] + [1] * 14, [2] * 14, [1] * 14 + [-1]):
            data["durations"][0] = invalid
            with self.assertRaises(AssertionError):
                measure_vector.summary(data)
        data["durations"][0] = [1] * 15
        with self.assertRaises(AssertionError):
            measure_vector.summary(dict(data, same_bits=False))
        with self.assertRaises(AssertionError):
            measure_vector.summary(dict(data, same_mask=False))

    def test_balanced_switches(self):
        flags = [
            dict(completed=i, cpu_active=v, changed_ns=125 + i)
            for i, v in overlap_audit.TURNS
        ]
        groups = overlap_audit.batches(flags)
        self.assertEqual(groups["active"], [1, 2, 10, 11, 13, 14, 22, 23])
        self.assertEqual(groups["quiet"], [4, 5, 7, 8, 16, 17, 19, 20])
        for bad in (flags[:-1], flags[::-1], flags[1:]):
            with self.assertRaises(AssertionError):
                overlap_audit.batches(bad)
        for extra in (False, True):
            selection = placement.settings(extra)
            orders = list(placement.orders(selection))
            for i in range(len(selection)):
                for k in selection:
                    self.assertEqual(sum(v[i] == k for v in orders), 2)
            self.assertTrue(all(set(r) == set(selection) for r in orders))

    def test_private_layout(self):
        for gap in stripe_gap.GAPS:
            pairs = stripe_gap.spans(gap)
            self.assertTrue(all(b - a == 16384 and a % 32 == 0 for a, b in pairs))
            self.assertEqual(pairs[2][0], 32768 + gap * 2)
            self.assertEqual(pairs[4][0], 65536 + gap * 4)
            self.assertLessEqual(pairs[-1][1], 98304 + 1024)
            self.assertTrue(
                all(b + gap == c for (_, b), (c, _) in zip(pairs, pairs[1:]))
            )
        with self.assertRaises(AssertionError):
            stripe_gap.spans(256)

    def test_binding_and_reduction_are_both_identified(self):
        from quality_matrix import signature, policy
        import bridge

        base = json.loads((HERE / "evidence" / "uabi3fwd.json").read_bytes())["config"]
        kind, obj, worker, runtime, tiles, arithmetic, fast, audit = base["reduction"]
        control, mid, inner, inner_mid = base["controls"]
        cfg = dict(
            verified_host=dict(build=bridge.PINS),
            reduction=dict(
                kind=kind,
                binaries={kind: obj},
                worker=worker,
                runtime=runtime,
                tiles=tiles,
                arithmetic=arithmetic,
                fast=dict(fast),
                audit=audit,
            ),
            float_layers=base["layers"],
            fusion=dict(calibration=base["calibration"]),
            fixed_kv=dict(scales=base["scales"]),
            sha=control,
            mid_sha=mid,
            inner_sha=inner,
            inner_mid_sha=inner_mid,
            gate_math=base["swiglu"],
            slot_tiles=base["slots"],
            token_writer=dict(binary=base["token"]),
            value_writer=dict(binary=base["value"]),
            fusion_policy=dict(
                keep_orbit=base["orbit"],
                extra_fp=base["extra"],
                fp16_scores=base["fp16"],
                series={
                    k: dict(sha=v[0], recipe=v[1]) for k, v in base["variants"].items()
                },
            ),
        )
        combined = signature({"pv": cfg})
        self.assertEqual(combined, dict(policy(base), binding=bridge.PINS))
        self.assertEqual(bridge.tag(combined), bridge.BOUND)
        cfg["reduction"]["fast"]["pilot"] = "a" * 64
        self.assertEqual(combined, signature({"pv": cfg}))
        cfg["reduction"]["fast"]["apply"] = "bank8"
        self.assertNotEqual(bridge.tag(signature({"pv": cfg})), bridge.BOUND)
        self.assertEqual(fast["apply"], "bank16")

    def test_verified_writer_compatibility(self):
        from token_patch import require_host_policy

        control = dict(
            verified_host=["f", "r"],
            fia="build",
            fia_trial=False,
            fia_stability=False,
            fia_documents=False,
            mass_panels=["16", "24", "32"],
            mass_pair=False,
            projected=False,
            host_grid=False,
            gate_math=["div"],
            reduction=["scaled"],
            route_fast=["folder", "probe"],
            reduction_check=False,
            check_tokens=False,
            free=False,
            trace_only=False,
            part=[],
            arms="both",
        )
        for phase in (
            dict(free=True),
            dict(trace_only=True),
            dict(part=[1], arms="guard"),
        ):
            target = dict(control, **phase)
            require_host_policy(SimpleNamespace(**target))
            for change in (
                dict(verified_host=None),
                dict(gate_math=["stock"]),
                dict(check_tokens=True),
                dict(fia_trial=True),
                dict(mass_panels=None),
            ):
                with self.assertRaises(AssertionError):
                    require_host_policy(SimpleNamespace(**dict(target, **change)))

    def test_alt_requires_its_own_calibrated_pairing(self):
        import bridge
        from risk_map import TAIL9

        path = HERE / "evidence" / "uabi3fwd.json"
        if not path.exists():
            self.skipTest("Needs a verified ABI configuration")
        base = json.loads(path.read_bytes())["config"]
        candidates = dict(base, orbit=TAIL9)
        self.assertEqual(upper_mass.ordered_tag(candidates), upper_mass.ORDERED_LIMIT9)
        self.assertEqual(bridge.tag(candidates), upper_mass.ORDERED_LIMIT9)
        self.assertEqual(
            bridge.tag(dict(candidates, binding=bridge.PINS)), bridge.BOUND9
        )
        self.assertNotEqual(bridge.tag(base), bridge.tag(candidates))
        with self.assertRaises(AssertionError):
            upper_mass.ordered_tag(dict(base, orbit=[0, 1]))
        spec = dict(
            paired=False,
            evidence=["a" * 64, "b" * 64, "c" * 64],
            legacy=dict(limit=52, binary="mixPrev16", sha=upper_mass.OLD_KERNEL),
            wide=dict(limit=68, binary="mix16", sha=upper_mass.NEW_KERNEL),
        )
        old = upper_mass.prior_signature(candidates, spec)
        self.assertEqual(bridge.tag(old), "fddb3fcffd55ba0b")
        doc = {"pv": {"mass_limits": spec, "verified_host": {}}}
        with patch.object(bridge, "check_report"):
            gate_evidence.check_policy(doc, dict(candidates, binding=bridge.PINS))
        with self.assertRaises(AssertionError):
            gate_evidence.check_policy({"pv": {"mass_limits": spec}}, candidates)

    def test_host_controls(self):
        import bridge

        path = HERE / "evidence" / "stable3timing.json"
        if not path.exists():
            self.skipTest("Needs control config")
        plan = json.loads(path.read_bytes())["groups"]["a0e86266957867ba"]["config"]
        plan["variants"] = {
            k: [upper_mass.NEW_KERNEL, upper_mass.BASE] for k in plan["variants"]
        }
        self.assertEqual(bridge.tag(plan), upper_mass.ORDERED_LIMIT)
        self.assertEqual(bridge.tag(dict(plan, binding=bridge.PINS)), bridge.BOUND)
        spec = dict(
            paired=False,
            evidence=["a" * 64, "b" * 64, "c" * 64],
            legacy=dict(limit=52, binary="mixPrev16", sha=upper_mass.OLD_KERNEL),
            wide=dict(limit=68, binary="mix16", sha=upper_mass.NEW_KERNEL),
        )
        doc = {"pv": {"mass_limits": spec, "verified_host": {}}}
        with patch.object(bridge, "check_report") as verify:
            gate_evidence.check_policy(doc, dict(plan, binding=bridge.PINS))
            verify.assert_called_once_with(doc)
            with self.assertRaises(AssertionError):
                gate_evidence.check_policy(doc, dict(plan, binding={}))
            with self.assertRaises(AssertionError):
                gate_evidence.check_policy(
                    doc, dict(plan, binding=bridge.PINS, fp16=False)
                )
        self.assertEqual(
            bridge.PINS["cpp"], sha256((HERE / "fia_bind.cpp").read_bytes()).hexdigest()
        )
        cfg = dict(
            verified_host=dict(
                build=bridge.PINS, inputs=dict(forward="a", reverse="b")
            ),
            reduction=dict(kind="scaled", audit=False, fast=dict(pilot="4" * 64)),
            gate_math=dict(variant="div"),
            mass_limits=dict(paired=False),
            fia=dict(source=bridge.PINS["cpp"], so=bridge.PINS["binding"], trial=False),
        )
        bridge.check_config(cfg)
        for field in (
            dict(reduction=dict(kind="tree")),
            dict(gate_math=dict(variant="stock")),
            dict(mass_limits=dict(paired=True)),
            dict(fia=dict(trial=True)),
        ):
            with self.assertRaises(AssertionError):
                bridge.check_config(dict(cfg, **field))

    def test_separate_speed_set(self):
        import workload as w
        from workload_audit import compare

        rows = {d: list(range(i * 1000, i * 1000 + 128)) for i, d in enumerate(w.SETS)}
        front = w.ordered(rows, "forward")
        second = w.ordered(rows, "forward", large=True)
        self.assertEqual((len(front), len(second)), (64, 256))
        self.assertFalse(set(front).intersection(second))
        self.assertEqual(second, w.ordered(rows, "reverse", large=True)[::-1])
        pairs = {v: ([3.0, 2.0, 6.0], [2.0, 1.0, 4.0]) for v in second}
        self.assertEqual(compare(pairs, 100, large=True)["wall_ci"], [1.5, 1.5])
        with self.assertRaises(AssertionError):
            compare(pairs, 100)
        for d in w.SETS:
            self.assertEqual([k for ds, k in second if ds == d], rows[d][16:80])
        self.assertFalse(set(w.FOLLOWUP.values()).intersection(w.PROMPTS.values()))

    def test_range_signature(self):
        root = HERE / "evidence"
        if not (root / "proofDiv3.json").is_file():
            self.skipTest("Need the three recorded panels")
        parent = json.loads((root / "proofDiv3.json").read_bytes())["config"]
        next_config = dict(parent, variants={})
        spec = dict(paired=False, evidence=[])
        for ctx in (16384, 24576, 32768):
            (rec,) = json.loads((root / f"range3x{ctx}.json").read_bytes())
            self.assertEqual(rec["original"], upper_mass.OLD_KERNEL)
            spec["legacy"] = dict(limit=52, binary="mixPrev16", sha=rec["original"])
            spec["wide"] = dict(limit=68, binary="mix16", sha=rec["candidate"])
            spec["evidence"].append(rec["source"])
            next_config["variants"][str(ctx)] = [rec["candidate"], upper_mass.BASE]
        self.assertEqual(upper_mass.prior_signature(next_config, spec), parent)
        for bad in (dict(spec, paired=True), dict(spec, legacy=spec["wide"])):
            with self.assertRaises(AssertionError):
                upper_mass.prior_signature(next_config, bad)
        with self.assertRaises(AssertionError):
            upper_mass.prior_signature(dict(next_config, fp16=False), spec)

    def test_mass_limits(self):
        example = """// Match the original e^-40 and e^52 guard in the new denominator units.
constexpr float MaxMass = 3.831008000716577e22f * (126.94450215f / 127.f);
    vcmpvs_ge(bits, compact, static_cast<float>(MinMass), 1, 1, 1, 1, 8);
    vcmpvs_le(bits + BlockBytes, compact, static_cast<float>(MaxMass), 1, 1, 1, 1, 8);"""
        out = upper_mass.patch(example)
        self.assertEqual(out.splitlines()[2:], example.splitlines()[2:])
        self.assertIn("e^68", out)
        with self.assertRaises(AssertionError):
            upper_mass.patch(example.replace("vcmpvs_ge", "//"))
        with self.assertRaises(ValueError):
            upper_mass.patch(out)
        compile(
            mass_live.SETTER.lstrip("\n").replace(
                "    def flagos_choose_mass", "def flagos_choose_mass"
            ),
            "<mode>",
            "exec",
        )
        compile("def test():\n" + mass_live.CROSS, "<cross>", "exec")

    def test_ring_order(self):
        prefix = "func.call @flagos_paged_pv_probability("
        consume = "func.call @flagos_paged_pv_page_tail("
        post = [
            f"sync_block_set[<VECTOR>, <PIPE_MTE3>, <PIPE_MTE2>] flag = %event_{i} "
            for i in (8, 11, 7)
        ]
        self.assertTrue(release_p.layout(prefix + "".join(post) + consume)["early"])
        self.assertFalse(release_p.layout(prefix + consume + "".join(post))["early"])
        for bad in (
            prefix + consume + post[0],
            prefix + post[0] + consume + "".join(post[1:]),
        ):
            with self.assertRaises(AssertionError):
                release_p.layout(bad)

    def test_gate_identity(self):
        spec = dict(
            variant="div", binary=gate_live.OBJECTS["div"], original=gate_live.STOCK
        )
        self.assertEqual(
            gate_live.proof(spec),
            dict(launch_groups=48, bands=8, binary=spec["binary"]),
        )
        for change in (
            dict(variant="peak"),
            dict(binary=spec["original"]),
            dict(original="bad"),
        ):
            with self.assertRaises(AssertionError):
                gate_live.proof({**spec, **change})

    def test_unchanged_epilogue(self):
        source = (
            HERE.parents[2]
            / "backends/ascend_910c/replay/c8-prefill-swiglu-pipeline-v1/kernels/swiglu_band.cce"
        )
        if not source.exists():
            self.skipTest("standalone replay directory without sealed C8 sources")
        raw = source.read_bytes().replace(b"\r\n", b"\n")
        got = dict(gate_variants.render(raw))
        self.assertEqual(tuple(got), gate_variants.NAMES)
        self.assertNotIn("vrec(gate", got["div"])
        self.assertIn("vrec(gate", got["newton"])
        self.assertEqual(got["peak"].count("vrec("), 2)
        for arm, body in got.items():
            self.assertIn("flagos_swiglu_band_" + arm + "(", body)
            self.assertEqual(
                body.split("    vbrcb(")[-1].replace("_band_" + arm + "(", "_band_32("),
                raw.decode().split("    vbrcb(")[-1],
            )
        with self.assertRaises(AssertionError):
            list(gate_variants.render(raw + b" "))


if __name__ == "__main__":
    unittest.main()
