"""Recompute 910C counters from raw profiles, including the final paired kernels. CPU only."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics
from pathlib import Path


def verify_kernel(blob, field):
    """Validate the main kernel across all three launches, including the final step."""
    if hashlib.sha256(blob).hexdigest() != field["sha256"]:
        raise ValueError("profile file checksum")
    prefix = "token_prefill_carried"
    (kernel,) = [k for k in field["kernels"] if k.startswith(prefix)]
    meta = field["kernels"][kernel]
    stream = io.StringIO(blob.decode("utf-8-sig"), newline="")
    rows = [r for r in csv.DictReader(stream) if r["Name"].startswith(prefix)]
    if len(rows) != 3 or meta["count"] != 3 or any(r["Name"] != kernel for r in rows):
        raise ValueError(f"{kernel}: expected three matching launches")
    if "Duration(us)" not in meta["median_counters"]:
        raise ValueError(f"{kernel}: missing duration")
    for key, expected in meta["median_counters"].items():
        values = [float(row[key]) for row in rows]
        if not all(map(math.isfinite, values)) or statistics.median(values) != expected:
            raise ValueError(f"{kernel}: counter mismatch for {key}")
    return len(rows), len(meta["median_counters"])


def expected(boundaries=False, include_final=False):
    boundaries = boundaries or include_final
    for ctx in (16384, 24576, 32768):
        yield f"vector_study_{ctx}_order", 8
        yield f"peer_{ctx}", 5
        if boundaries:
            yield f"vector_study_{ctx}_carry", 8
            yield f"vector_study_{ctx}_edge", 9
        if include_final:
            yield f"boost_{ctx}", 5
    if boundaries:
        yield "scheduled_fixed_timing", 6
    if include_final:
        yield "edge_fixed_timing", 6


def validate(root, files, boundaries=False, include_final=False):
    paths = set()
    launches = counters = 0
    for tag, modes in expected(boundaries, include_final):
        path = (root / files[tag]).resolve(strict=True)
        path.relative_to(root)
        report = json.loads(path.read_bytes())
        profiles = report["ranks"]["0"]["profiles"]
        if len(profiles) != modes or set(profiles) != set(report["config"]["profile"]):
            raise ValueError(f"{tag}: unexpected profiling modes")
        base = path.parent / "profiles"
        for mode, fields in profiles.items():
            for phase in ("direct", "graph"):
                field = fields[phase]
                detail = (base / field["csv"]).resolve(strict=True)
                detail.relative_to(base / mode / phase)
                if detail in paths:
                    raise ValueError(f"duplicate profile {detail}")
                paths.add(detail)
                try:
                    n, m = verify_kernel(detail.read_bytes(), field)
                except (KeyError, ValueError) as exc:
                    raise ValueError(f"{tag}/{mode}/{phase}: {exc}") from exc
                launches += n
                counters += m
    return {"files": len(paths), "launches": launches, "medians": counters}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("filemap", type=Path)
    parser.add_argument(
        "--boundaries",
        action="store_true",
        help="Include carry, edge DMA and the scheduled fixed-gain comparison.",
    )
    parser.add_argument(
        "--include-final",
        action="store_true",
        help="Include all boundary studies and the three matching edge schedules.",
    )
    parser.add_argument(
        "--root", type=Path, default=Path("/data/flagos-qwen3-int8-2507/reports")
    )
    args = parser.parse_args()
    result = validate(
        args.root.resolve(strict=True),
        json.loads(args.filemap.read_bytes()),
        args.boundaries,
        args.include_final,
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
