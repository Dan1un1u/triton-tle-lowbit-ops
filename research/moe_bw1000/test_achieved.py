"""Calibration and clock integrals must not silently admit another run."""
import json
from pathlib import Path
import unittest

import achieved


def get(key):
    return json.loads((Path(__file__).with_name("evidence")/(key+".json")).read_bytes())


class Calibration(unittest.TestCase):
    def setUp(self):
        self.probe = get("m08d-op")
        self.timing = get("m183r-accounting")

    def test_historical_probes_with_invalid_siblings(self):
        self.assertGreater(self.probe["checks"]["1"]["eager"], 0)
        values = achieved.rates(self.timing, self.probe)
        self.assertAlmostEqual(values["control"]["copy_GBs"], 1123.839, places=3)
        r = values["decode"]["productgate"]
        self.assertAlmostEqual(r["relative_to_copy"], 1101.46762 / 1123.83901)
        self.assertAlmostEqual(r["useful_TOPs"], 2.196929, places=6)

    def test_replay_and_eager_required(self):
        self.probe["checks"]["32"]["graph"][2] = 1
        with self.assertRaises(AssertionError):
            achieved.calibration(self.probe)

    def test_probe_traffic_consistency(self):
        self.probe["rates"]["22"]["GBs"] *= 2
        with self.assertRaises(AssertionError):
            achieved.calibration(self.probe)

    def test_reject_other_device(self):
        self.timing["bus"] += 1
        with self.assertRaises(AssertionError):
            achieved.rates(self.timing, self.probe)

    def test_do_not_use_logical_GBs_as_counter_readout(self):
        gate = self.timing["prefill_lab"]["on_device"]["gate"]
        gate["device_GBs"] = gate["logical_GBs"]
        with self.assertRaises(AssertionError):
            achieved.rates(self.timing, self.probe)


class Clocks(unittest.TestCase):
    def setUp(self):
        metadata = dict(vgprs=128, spills=0, waves=4, lds=16384, limit=16)
        self.obj = dict(stock=dict(metadata, sha256="a"), probe=dict(metadata, sha256="b"))
        slot = dict(driver_prediction=12, span_ticks=1000, integral_wave_ticks=800000,
                    max_global=1200, mean=10, one_tick_range=[9.8, 10.2],
                    above_prediction=True, placement_checked=True,
                    same_tick=0, empty_slots=0, waves=16384, mask_bits=8, mask_counts={"8": 80},
                    slot_conflicts=0, peak_per_location=16, hard_cap=16, local_weighted=10.2)
        self.row = dict(stock_us=[1.]*4, probe_us=[1.02]*4, median_waves=10, driver=12,
                        probe_time_ratio=1.02, valid=True, above_prediction=28,
                        wave_intervals=[slot.copy() for _ in range(28)])

    def test_model_mismatch_not_clamped(self):
        r = achieved.windows(self.obj, self.row, 80)
        self.assertEqual(r["waves_per_cu"], 10)
        self.assertEqual(r["exceeds_driver"], 28)

    def test_uncertain_mapping(self):
        self.row["wave_intervals"][0]["placement_checked"] = False
        self.row["valid"] = False
        self.assertIsNone(achieved.windows(self.obj, self.row, 80)["local_waves"])

    def test_inconsistent_wave_integral(self):
        self.row["wave_intervals"][3]["integral_wave_ticks"] += 1
        with self.assertRaises(AssertionError):
            achieved.windows(self.obj, self.row, 80)

    def test_probe_must_keep_same_vgpr_count(self):
        self.obj["probe"]["vgprs"] += 1
        with self.assertRaises(AssertionError):
            achieved.windows(self.obj, self.row, 80)
