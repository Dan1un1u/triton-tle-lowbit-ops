"""Create an isolated, disposable checkout of an EW16 interpolation variant."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
BACKEND = Path("src/lowbit_ops/backends/kunlun_p800")
LONG = BACKEND/"native/p800_history_640_depth3.xpu"
SHORT = BACKEND/"native/p800_critical_early_kv.xpu"
CODES = BACKEND/"prefill/cohort_plan_position64.py"
ORACLE = Path("benchmarks/kunlun_p800/harness/pv_rounding.py")
BASE = "54aa487248797be5b281862ea83fb8459fafc0c9"


def git(path,*cmd):
    return subprocess.check_output(["git","-C",str(path),*cmd],text=True).strip()


def substitute(text,old,new,n):
    assert text.count(old) == n,(old,text.count(old))
    return text.replace(old,new)


def variant(path, text, kind):
    assert kind in ("reverse","reverse_guard","shift")
    rev = kind != "shift"
    # The reverse LUT is already zero in binary16 at -18.8125.
    # Keep 64 unused slots above the hardware upper bound. No reference changes.
    ceiling = "18.8125f" if kind=="reverse_guard" else "20.8125f"
    if path == LONG:
        # Reversing the matrix store scale translates x to -x for the LUT.
        # It does not change either integer operand or the INT32 accumulator.
        if rev:
            text = substitute(text,"mm_cfg(0,1.f/160000.f,0,1)",
                              "mm_cfg(0,(PV_TYPE==1 ? -1.f:1.f)/160000.f,0,1)",2)
        for anchor in ("anchor","tail_anchor"):
            lo = f"-11.15625f-{anchor}" if rev else f"-17.34375f+{anchor}"
            hi = f"{ceiling}-{anchor}" if rev else f"14.625f+{anchor}"
            text = substitute(text,f"(PV_TYPE==1 ? -20.8125f:-72.f)+{anchor}",
                              f"(PV_TYPE==1 ? {lo}:-72.f+{anchor})",2)
            text = substitute(text,f"(PV_TYPE==1 ? 11.15625f:55.875f)+{anchor}",
                              f"(PV_TYPE==1 ? {hi}:55.875f+{anchor})",2)
    elif path == SHORT:
        if rev:
            text = substitute(text,"mm_cfg(0,1.f/160000.f,0,1)",
                              "mm_cfg(0,(PV_SHORT ? -1.f:1.f)/160000.f,0,1)",1)
        text = substitute(text,"range_bits(-20.8125f+bias),5,range_bits(11.15625f+bias)",
                          f"range_bits(-11.15625f-bias),5,range_bits({ceiling}-bias)" if rev else
                          "range_bits(-17.34375f+bias),5,range_bits(14.625f+bias)",1)
    elif path == CODES:
        text = substitute(text,"torch.arange(1024, dtype=torch.float64) / 32.0 - 20.8125",
                          "11.15625 - torch.arange(1024, dtype=torch.float64) / 32.0" if rev else
                          "torch.arange(1024, dtype=torch.float64) / 32.0 - 17.34375",1)
    elif path == ORACLE:
        if rev:
            text = substitute(text,"torch.arange(1024,dtype=torch.float64) / 32. - 20.8125",
                              "11.15625 - torch.arange(1024,dtype=torch.float64) / 32.",1)
            text = substitute(text,"    lo = torch.where(causal, (anchors+gain-20.8125).half(), (anchors-20.8125).half())\n    x.sub_(lo)",
                              "    hi = torch.where(causal, (anchors+gain+11.15625).half(), (anchors+11.15625).half())\n    x = hi - x",1)
        else:
            text = substitute(text,"20.8125","17.34375",3)
    else:
        raise ValueError(path)
    return text


def make(root,kind):
    assert __debug__ and not root.exists()
    assert not root.is_relative_to(ROOT)
    head = git(ROOT,"rev-parse","HEAD")
    git(ROOT,"clone","-q","--no-checkout","--no-local","--no-tags",str(ROOT),str(root))
    git(root,"switch","-q","--detach",head)
    git(root,"remote","remove","origin")
    hashes = {}
    for p in (LONG,SHORT,CODES,ORACLE):
        assert git(root,"rev-parse",f"HEAD:{p.as_posix()}") == git(root,"rev-parse",f"{BASE}:{p.as_posix()}")
        f = root/p
        updated = variant(p,f.read_text(encoding="utf-8"),kind).encode("utf-8")
        f.write_bytes(updated)
        hashes[str(p)] = hashlib.sha256(updated).hexdigest()
    git(root,"diff","--check")
    result = dict(variant=kind,from_commit=head,files=hashes)
    print(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("kind",choices=("reverse","reverse_guard","shift"))
    args = parser.parse_args()
    make(args.out.resolve(),args.kind)
