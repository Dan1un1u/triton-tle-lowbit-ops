"""Regression checks for evidence provenance and reporting of resident memory."""

import unittest
from pooled import cohort_sources
from columns_capacity import C, W, diagnostic, match_outputs
from tp_modes import weight_budget


def probe(name):
    meta = dict(
        devices="8,9",
        shard=0,
        base="base",
        snapshot="snapshot",
        head="same",
        samples=2,
        act="exact",
        gate_silu="boundary",
        variant="dual_square",
        decode="down",
        decode_packet=True,
        topk="both",
        window=True,
        split_router=True,
        profile=False,
        panel=False,
        capture=False,
        placement_log=False,
        memory_probe=True,
        tp_codec=name,
    )
    records = []
    for i in range(4):
        for rank in range(2):
            records.append(
                dict(
                    rank=rank,
                    request=i,
                    codec=name,
                    peer_weight_layers=48 if name == W else 0,
                    peer_weight_bytes=weight_budget(W) if name == W else 0,
                    prefill_ipc_bytes=(64 if name == W else 41) * 2**20,
                    after=dict(
                        allocated=2,
                        device_free=30,
                        device_total=100,
                        peak_allocated=40 if i < 2 else 12 + rank,
                        peak_reserved=45,
                    ),
                )
            )
    return dict(manifest=meta, inputs=["a", "b"], runs=records)


class Capacity(unittest.TestCase):
    def test_replay_pins(self):
        specs = [("seq48late", "final", "a"), (W, "twinwide", "b"), (C, "columns", "c")]
        source = cohort_sources(specs, [(W, "qa", "stage"), (W, "retr", "stage")])
        self.assertEqual(source["qa"][W], "stage")
        self.assertEqual(source["rep"][W], "twinwide")
        for row in [
            [(W, "rep", "columns")],
            [(W, "qa", "stage"), (W, "qa", "other")],
            [(W, "rep", "../")],
        ]:
            with self.assertRaises(ValueError):
                cohort_sources(specs, row)

    def test_separate_diagnostic(self):
        inputs = {name: probe(name) for name in (C, W)}
        m = diagnostic(inputs)
        self.assertEqual(m["modes"][C]["peak_allocated_gib"] * 2**30, 13)
        self.assertEqual(m["modes"][W]["warmup_peak_allocated_gib"] * 2**30, 40)
        for key, val in [("peer_weight_bytes", 1024), ("rank", 1), ("request", 1)]:
            bad = {name: probe(name) for name in (C, W)}
            bad[C]["runs"][0][key] = val
            with self.assertRaises(AssertionError):
                diagnostic(bad)
        inputs[W]["manifest"]["devices"] = "0,1"
        with self.assertRaises(AssertionError):
            diagnostic(inputs)

    def test_pairs_follow_inputs(self):
        def shard(indices):
            return [
                dict(
                    manifest=dict(devices="4,5", shard=2),
                    rows={
                        C: [
                            dict(input_hash=i, output_hash=i, domain="q")
                            for i in indices
                        ]
                    },
                )
            ]

        self.assertEqual(match_outputs(shard([0, 1]), shard([1, 0]), C, C)["same"], 2)
        with self.assertRaises(AssertionError):
            match_outputs(shard([1, 1]), shard([0, 1]), C, C)
