"""Prepare a private C8 replay tree without importing a historical project into main."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile
import zipfile

PIN = "feb8d435b6767079cb2ae6577342a59add662054"
HERE = Path(__file__).resolve().parent


def prepare(root):
    root.mkdir(mode=0o700)
    with tempfile.TemporaryFile() as archive:
        subprocess.run(
            [
                "git",
                "-c",
                "core.autocrlf=false",
                "archive",
                "--format=zip",
                PIN,
                "backends/ascend_910c/replay",
                "benchmarks/ascend_910c",
                "research/pv_quant",
            ],
            cwd=HERE.parents[2],
            stdout=archive,
            check=True,
        )
        archive.seek(0)
        with zipfile.ZipFile(archive) as files:
            files.extractall(root)
            for item in files.infolist():
                if not item.is_dir() and (item.external_attr >> 16) & 0o111:
                    (root / item.filename).chmod(0o700)
    bench = root / "benchmarks/ascend_910c"
    fusion = root / "research/pv_quant/fusion910c"
    kernel = root / "backends/ascend_910c/replay/c8_attention"
    for name in ("attention.py", "attention_worker.py"):
        shutil.copyfile(HERE / name, bench / name)
    for name in ("shared-s8.mlir", "probability_nz_v3.cce"):
        shutil.copyfile(HERE / "c8_attention/kernels" / name, kernel / "kernels" / name)
    shutil.copyfile(HERE / "joint.py", fusion / "joint.py")
    path = fusion / "study.py"
    text = path.read_text(encoding="utf-8")
    for anchor, replacement in [
        (
            '"--private", "--no-expand"',
            '"--source", str(HERE.parents[2]), "--private", "--no-expand"',
        ),
        (
            '    for path in (bench, stage / "live_probe.py", stage / "c8_live_joint.py"):',
            "    import joint\n    joint.install(m, stage, cfg, study)\n"
            '    for path in (bench, stage / "live_probe.py", stage / "c8_live_joint.py"):',
        ),
    ]:
        if text.count(anchor) != 1:
            raise ValueError(anchor)
        text = text.replace(anchor, replacement)
    path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    prepare(parser.parse_args().destination.resolve())
