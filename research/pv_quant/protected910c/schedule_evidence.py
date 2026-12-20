"""Read measured graph times after validating the complete kernel dispatch."""

import audit


def complete(run):
    """Include the eight protected layers. Condition on the same ordering."""
    result = {}
    base = "f16" if run["config"]["mid"] else "s8"
    for rank, sample in run["ranks"].items():
        seq = sample["layer_order"]["sequence_ms"]
        per_layer = {k: [v / 48 for v in values] for k, values in seq.items()}
        result[rank] = {
            sched: {
                control: audit.latency(per_layer[control], times)
                for control in (base, "cann", "inner16", "guard")
                if control != sched
            }
            for sched, times in per_layer.items()
            if sched.startswith("guard_")
        }
    return result


def screen(run):
    """Measure each single modification of fast3 against its actual anchor."""
    names = run["config"]["vector_study"]
    if "fast3" not in names or len(names) < 2:
        return None
    return {
        rank: {
            name: {
                boundary: audit.latency(
                    sample[boundary]["fast3"], sample[boundary][name]
                )
                for boundary in ("times", "ready")
            }
            for name in names
            if name != "fast3"
        }
        for rank, sample in run["ranks"].items()
    }
