import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


HARNESS = Path(__file__).resolve().parents[1] / "benchmarks/kunlun_p800/harness"
SCOPES = ("SCALE_CHECK_READ", "RANGE_FLAGS_READ", "BOUNDED_ROUTES_SUBMIT", "REPAIR_PLAN")


def trace_events(pid):
    phases = [f"P{i}" for i in range(1, 5)] + [f"D{i:03d}" for i in range(1, 128)]
    for index, phase in enumerate(phases):
        start = index * 1000
        yield dict(ph="X", ts=start, dur=900, name="P800_TIMELINE_PORTABLE_" + phase)
        # A launch named exactly like the P2 marker must remain a kernel.
        duplicate = "P800_TIMELINE_PORTABLE_P2"
        yield dict(ph="X", ts=start + 3, dur=3, name=duplicate, pid=100, cat="TaskSystemKernel")
        yield dict(ph="X", ts=start + 10, dur=550, name=duplicate if index==1 else "attention", pid=pid, cat="cluster")
        yield dict(ph="X", ts=start + 15, dur=5, name="other", pid="XPU1 HW(0000:2e:00.0)", cat="cluster")
        if phase.startswith("P"):
            for layer in range(48):
                for offset, scope in enumerate(SCOPES):
                    yield dict(ph="X", ts=start + 20 + layer * 8 + offset, dur=2, name="P800_SCOPE_" + scope)


class P800ProfileTrackTest(unittest.TestCase):
    def test_both_summaries_follow_logical_device_zero_on_each_card(self):
        for pci in ("0000:bb:00.0", "0000:16:00.0"):
            with self.subTest(pci=pci), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                pid = f"XPU0 HW({pci})"
                trace = root / "trace.json"
                trace.write_text(json.dumps({"traceEvents": list(trace_events(pid))}, separators=(",", ":")))
                output = root / "phase.json"
                subprocess.run([
                    sys.executable, str(HARNESS / "collect_current_paired_phases.py"),
                    "portable", str(trace), str(output),
                ], cwd=root, check=True, capture_output=True)
                subprocess.run([
                    sys.executable, str(HARNESS / "summarize_current_host_scopes.py"), str(trace),
                ], cwd=root, check=True, capture_output=True)
                phases = json.loads(output.read_text())
                scopes = json.loads((root / "scope-phases.json").read_text())
                self.assertEqual(phases["hardware_track"], pid)
                self.assertEqual(scopes["hardware_track"], pid)
                self.assertEqual(phases["traced_kernel_counts"], {"cluster": 131})
                self.assertEqual(phases["phases"]["D"]["launched"], 127)
                self.assertEqual(phases["phases"]["P2"]["kernels"][0]["kernel"], "__unresolved_range_alias__")
                self.assertEqual(phases["phases"]["P2"]["busy_ms"], 0.55)
                for scope in SCOPES:
                    self.assertEqual(scopes["summary"][scope]["n"], 192)
                    self.assertGreater(scopes["summary"][scope]["recorded_device_overlap_ms"], 0)


if __name__ == "__main__":
    unittest.main()
