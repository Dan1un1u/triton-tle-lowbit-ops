"""Convert the operator CSV into the device intervals for three ACLGraph replays."""
import csv
from decimal import Decimal
from statistics import median


def graph_timeline(root, sampled, digest):
    path = root / sampled["csv"]
    assert digest(path) == sampled["sha256"]
    with path.open(newline="") as stream:
        events = list(csv.DictReader(stream))
    assert events and len(events) % 3 == 0
    start_key = next(key for key in events[0] if key.lower().startswith("start time"))
    events.sort(key=lambda row: Decimal(row[start_key]))
    stride = len(events) // 3
    replays = [events[i:i + stride] for i in range(0, len(events), stride)]
    names = [[row["Name"] for row in replay] for replay in replays]
    assert names[0] == names[1] == names[2], names
    traces, spans, gaps = [], [], []
    for replay in replays:
        origin = Decimal(replay[0][start_key])
        end = gap = Decimal(0)
        result = []
        for row in replay:
            start = Decimal(row[start_key]) - origin
            duration = Decimal(row["Duration(us)"])
            gap += max(Decimal(0), start - end)
            end = max(end, start + duration)
            result.append({"kernel": row["Name"], "start_us": float(start), "duration_us": float(duration)})
        traces.append(result)
        spans.append(float(end))
        gaps.append(float(gap))
    return {"replays": traces, "span_median_us": median(spans), "positive_gap_median_us": median(gaps)}
