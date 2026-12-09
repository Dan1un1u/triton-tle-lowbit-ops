"""Export prefill device tasks and preserve the observed operator signatures."""
import csv
from collections import Counter, defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path

from analyze_route_ab import export


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as file:
        yield from csv.DictReader(file)


def summarize(path):
    rows = list(read_rows(path))
    assert rows and len({row["Device_id"] for row in rows}) == 1
    groups = Counter()
    totals = defaultdict(float)
    names = {}
    starts = []
    ends = []
    for row in rows:
        elapsed = float(row["Task Duration(us)"])
        if elapsed <= 0:
            continue
        start = Decimal(row["Task Start Time(us)"].strip())
        starts.append(start)
        ends.append(start + Decimal(row["Task Duration(us)"].strip()))
        key = (row["OP Type"], row["Task Type"], row["Input Shapes"], row["Output Shapes"],
               row["Input Data Types"], row["Output Data Types"])
        groups[key] += 1
        totals[key] += elapsed / 1000
        names.setdefault(key, row["Op Name"])
    signatures = [
        {"type": key[0], "task": key[1], "input": key[2], "output": key[3], "input_dtypes": key[4],
         "output_dtypes": key[5], "name": names[key], "count": n, "ms": totals[key]}
        for key, n in sorted(groups.items(), key=lambda item: -totals[item[0]])
    ]
    return {"tasks": len(rows), "device": rows[0]["Device_id"], "signature": signatures,
            "span_ms": float(max(ends) - min(starts)) / 1000}


def main():
    source = Path("/trace")
    destination = Path("/result")
    host_path = source / "optimized.json"
    host = json.loads(host_path.read_bytes())
    assert host["completed"] and host["physical_devices"] == [2, 3]
    assert host["setup"]["graph"] == "FULL_DECODE_ONLY"
    evidence = {}
    for rank in (0, 1):
        for chunk in range(1, 5):
            directory = Path(f"rank{rank}") / f"chunk{chunk}"
            task_file = export(source / "prefill-traces" / directory, destination / directory)
            record = summarize(task_file)
            record.update(rank=rank, chunk=chunk, path=str(task_file.relative_to(destination)),
                          sha256=sha256(task_file.read_bytes()).hexdigest())
            evidence[str(directory)] = record
            (destination / "index.partial.json").write_text(json.dumps(evidence, indent=2) + "\n")
            print("FLAGOS_PREFILL_EXPORT", rank, chunk, record["tasks"], len(record["signature"]),
                  record["span_ms"], flush=True)
    result = {"completed": True, "traces": evidence, "host_report_sha256": sha256(host_path.read_bytes()).hexdigest()}
    (destination / "inventory.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
