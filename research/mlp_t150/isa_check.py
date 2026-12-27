"""Run via docker exec -i inside a warmed diagnostic process. No raw ELF exported."""

import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import subprocess


def run(*argv):
    return subprocess.check_output(argv, text=True)


def summarize(f):
    if b"bi-iluvatar-ilurt--ivcore-1-1-0" not in f.read_bytes():
        raise ValueError(
            "inspect the target note before selecting a different disassembler"
        )
    meta = json.loads(f.with_suffix(".json").read_bytes())
    ir = f.with_suffix(".llir").read_text()
    isa = run("llvm-objdump", "--mcpu=ivcore11", "-d", str(f))
    lines = [
        x.split("//")[0].strip().split()[0]
        for x in isa.splitlines()
        if x.startswith((" ", "\t")) and x.strip()
    ]
    counts = Counter(lines)
    return dict(
        target=meta["target"],
        note="bi-iluvatar-ilurt--ivcore-1-1-0",
        mcpu="ivcore11",
        enable_fp_fusion=meta.get("enable_fp_fusion"),
        ir_ops=dict(
            Counter(re.findall(r"\b(?:fadd|fmul|llvm\.fma|llvm\.fmuladd)\b", ir))
        ),
        opcodes=counts,
        static_instructions=sum(n for k, n in counts.items() if not k.startswith(".")),
        unknown=sum(n for k, n in counts.items() if k.startswith(".")),
    )


def main():
    data = {}
    for rank in (0, 1):
        probe = Path("/reports") / f"mlp-r{rank}.json"
        launched = json.loads(probe.read_bytes())
        cache = Path("/tmp/torchinductor_root/triton") / str(rank)
        out = {}
        for record in launched["jit"]:
            if not (record["graph_capture"] or record["first_warmup"]):
                continue
            name = record["name"]
            for f in cache.glob("*/" + name + ".cubin"):
                h = hashlib.sha256(f.read_bytes()).hexdigest()
                if h == record["binary"]:
                    out[name + "-" + h[:8]] = dict(
                        name=name,
                        sha256=h,
                        graph_capture=record["graph_capture"],
                        first_warmup=record["first_warmup"],
                        **summarize(f),
                    )
                    break
            else:
                raise RuntimeError(("missing launched cubin", rank, name))
        data[str(rank)] = out
    print(json.dumps(data, sort_keys=True))


if __name__ == "__main__":
    main()
