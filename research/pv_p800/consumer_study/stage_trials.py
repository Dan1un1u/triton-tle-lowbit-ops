"""Create a private diagnostic checkout from one verified P800 case."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import shutil

HERE=Path(__file__).resolve().parent
STEM="p800_history_640_depth3"


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main(case,out):
    assert __debug__ and not out.exists() and not out.is_symlink()
    ctrl=json.loads((case/"case.json").read_bytes())
    proof=json.loads((case/"fixed.json").read_bytes())["formal"]
    assert ctrl["case"]=="prefix-live-local" and ctrl["board"]==proof["board"]
    assert proof["n"]==9 and proof["prefix_io"]==[0,96,192]
    src=case/"run"
    for file,key in (("long_variant/"+STEM+".xpubin","k640"),
                     ("p800_critical_early_kv.xpubin","early_sha"),
                     ("px_sample_pipe.xpubin","sampler_sha")):
        assert digest(src/file)==proof[key],file
    ignores=shutil.ignore_patterns("length_*","traces","cache","results","live-tensors","__pycache__","*.pyc")
    assert src.resolve()!=out.resolve() and src.resolve() not in out.resolve().parents
    shutil.copytree(src,out,ignore=ignores,symlinks=True)
    # Import the optional second post-repair audit under a private name.
    # time_bank.py still loads the untouched original in this trial.
    shutil.copyfile(HERE.parent/"saturate_bench.py",out/"confirm_layer.py")
    for filename in ("region_inputs.json","relax_inputs.json","time_bank.py","row_compensation.py",
                     "confirm_bank.py","fold_check.py","pack_costs.py","consumer_waves.py","grouped_scales.py","held_replay.py","phase_check.py","plans.json","common_plans.json"):
        if not (HERE/filename).is_file():
            continue
        assert not (out/filename).exists() and not (out/filename).is_symlink()
        shutil.copyfile(HERE/filename,out/filename)
    print("STAGED",proof["board"],proof["k640"])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("case",type=Path)
    p.add_argument("out",type=Path)
    opts=p.parse_args()
    main(opts.case,opts.out)
