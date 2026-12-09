"""Record compiler outputs emitted by the operator validation process."""

import hashlib
import json
import re
from contextlib import contextmanager
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


@contextmanager
def record_compilation(path):
    import triton
    from triton.compiler.compiler import make_backend

    target = triton.runtime.driver.active.get_current_target()
    backend = make_backend(target)
    extensions = getattr(backend, "binary_extensions", {backend.binary_ext})
    try:
        flagtree = version("flagtree")
    except PackageNotFoundError:
        flagtree = None
    report = {"target": str(target), "triton": triton.__version__, "flagtree": flagtree,
              "status": "running", "variants": []}
    previous = triton.knobs.compilation.listener

    def save():
        pending = path.with_name(path.name + ".tmp")
        pending.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)

    def record(*, src, metadata, metadata_group, times, cache_hit):
        if previous is not None:
            previous(src=src, metadata=metadata, metadata_group=metadata_group, times=times, cache_hit=cache_hit)
        fn = getattr(src, "fn", None)
        module = getattr(getattr(fn, "fn", fn), "__module__", "")
        if not module.startswith("quant_attention."):
            return
        binaries = []
        ttir = None
        for name, location in metadata_group.items():
            suffix = name.rsplit(".", 1)[-1]
            if suffix in extensions:
                data = Path(location).read_bytes()
                binaries.append({"name": name, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
            elif suffix == "ttir":
                ttir = Path(location).read_text(encoding="utf-8")
        row = {"kernel": src.name, "module": module, "target": str(metadata["target"]),
               "hash": metadata["hash"], "cache_hit": cache_hit,
               "lowering_us": dict(times.lowering_stages), "binaries": binaries}
        if ttir is not None:
            row["tle_load_flags"] = sorted(set(re.findall(r"tt\.load\.async\s*=\s*(true|false)", ttir)))
            row["int8_dots_in_ttir"] = sum("tt.dot" in line and line.count("xi8>") >= 2 for line in ttir.splitlines())
        report["variants"].append(row)
        save()

    save()
    triton.knobs.compilation.listener = record
    try:
        yield
    except Exception as error:
        report["status"] = "failed"
        report["exception"] = type(error).__name__
        raise
    else:
        report["status"] = "passed"
    finally:
        triton.knobs.compilation.listener = previous
        save()
