"""Build an isolated task adapter. All vLLM, C8 and PV calculation paths are unchanged."""

import argparse
import shutil
from pathlib import Path

from prepare_short_qa import digest

BASE = Path(__file__).resolve().parent


def stage(path, base=BASE):
    path = Path(path)
    path.mkdir(mode=0o700, exist_ok=False)
    for p in base.glob("*.py"):
        if p.name not in {
            "paired_tasks.py",
            "float_control.py",
            "prepare_longbench.py",
        }:
            shutil.copy2(p, path / p.name)
    for key in ("mixed/plan.json", "articles/cases.csv"):
        file = path / "diagnostics" / key
        file.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(base / "diagnostics" / key, file)
    old = "from prepare_longbench import DATA, TEMPLATE, VERSION, digest"
    new = old.replace("prepare_longbench", "prepare_short_qa")
    tasks = (base / "paired_tasks.py").read_text(encoding="utf8")
    assert tasks.count(old) == 1 and tasks.count('manifest["total"] == 503') == 1
    assert tasks.count("def benchmark_score(") == 1
    text = tasks.split("def benchmark_score(")[0].rstrip() + "\n\n\n"
    text = text.replace(old, new).replace(
        'manifest["total"] == 503', 'manifest["total"] == 1024'
    )
    # The device stage in both launchers loads one self-contained task module.
    text += (base / "short_answer.py").read_text(encoding="utf8")
    with (path / "paired_tasks.py").open("wb") as f:
        f.write(text.encode())
    src = (base / "float_control.py").read_text(encoding="utf8")
    assert src.count(old) == 1
    (path / "float_control.py").write_bytes(src.replace(old, new).encode())
    for name in ("live.py", "live_probe.py", "center_runtime.py", "mixed_depth.py"):
        assert digest(path / name) == digest(base / name)
    return digest(path / "paired_tasks.py")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    print("STUDY", stage(p.parse_args().out))


if __name__ == "__main__":
    main()
