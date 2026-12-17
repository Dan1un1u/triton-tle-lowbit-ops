"""Audit exported 910C PV experiments and optional CPU write-count predictions."""
import argparse
import json
from pathlib import Path


def check(report, frozen, prediction=None, diagnostic=False):
    assert report["completed"] and report["rounds"] == 24
    assert (report["query"], report["context"]) == (8192, 32768)
    assert report["binary_sha256"]["s8"] == frozen["binary_sha256"]["s8"]
    maximum = 0.
    for rank in ("0", "1"):
        row = report["ranks"][rank]
        assert row["fixture_sha256"] == frozen["ranks"][rank]["fixture_sha256"]
        for case in ("normal", "forced_fallback"):
            test = row["checks"][case]
            for key in ("finite", "old_flags_equal", "same_contract_flags_equal",
                        "rejected_output_bitwise"):
                assert test[key], (rank, case, key)
            assert test["sample_tiles"] == [0, 960, 1024, 4096, 8128]
            error = test["same_contract"]["complete"]
            assert 0 <= error < .01, (rank, case, error)
            maximum = max(maximum, error)
            probe = test["handoff"]
            for key in ("qk_mismatched", "pv_mismatched", "masked_p_nonzero"):
                assert probe[key] == 0, (rank, case, key)
            if diagnostic:
                assert probe["p_mismatched"] > 0, "Expected a negative control"
            else:
                assert probe["p_mismatched"] == 0, (rank, case, probe)
            if prediction is not None:
                assert probe["split_groups"] == probe["expected_groups"]
    if prediction is not None:
        # Only rank zero was profiled. This metric includes the QK scores.
        kernels = report["ranks"]["0"]["profiles"]["paged_int8_pv"]["MemoryAccess"]["kernels"]
        main, = [row for name, row in kernels.items() if "token_prefill_carried" in name]
        actual = main["median_counters"]["aic_L0C_to_GM_datas(KB)"]
        assert actual == prediction, (actual, prediction)
    return maximum


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle", nargs="?", type=Path, default=folder/"optimized_results.json")
    args = parser.parse_args()
    frozen = json.loads((folder/"shared_results.json").read_text())["512fast"]
    results = json.loads(args.bundle.read_text())
    predictions = {p["rank"]: p["by_ratio"] for p in results.pop("predictions")}
    assert set(predictions) == {0, 1} and results
    for name, report in results.items():
        prediction = None
        if name.startswith("adaptive"):
            prediction = predictions[0][name[len("adaptive"):]]["predicted_L0C_to_GM_KB"]
        error = check(report, frozen, prediction, diagnostic=name == "lean")
        print(name, "expected code mismatch" if name == "lean" else "OK", f"{error:.6%}")
