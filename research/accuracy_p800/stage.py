"""Copy a verified release trial and install evaluation-only probes in the copy."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BENCH = ROOT / "benchmarks/kunlun_p800"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_final_driver(cfg, build, lock):
    """Reject changes to the warmed-up EF experiment before loading 30B."""
    if not __debug__:
        raise RuntimeError("Enable assertions")
    name=cfg["arms"]
    assert lock["runs"]==["EF","B","A"] and name in lock["runs"]
    assert cfg["panel"]=="unseen" and cfg["dataset"]==lock["manifest"]
    assert cfg["engine"]=={"EF":"portable","B":"w8a8","A":"bf16"}[name]
    assert cfg["pages"] and not any(cfg[k] for k in ("repeat","rotate","all_pages"))
    assert cfg["indices"]==list(range(576))
    assert cfg["preheat"]==lock["preheat_inputs"]
    assert cfg["timeline"]==lock["timeline"][name]
    assert set(cfg["drivers"])=={"study_run.py","study_worker.py","unseen.py","lock.json"}
    assert all(sig==lock["instrumentation"][p] for p,sig in cfg["drivers"].items() if p!="lock.json")
    if name=="EF":
        assert set(lock["binaries"])=={"binary","early","sampler"}
        assert {k:build[k] for k in lock["binaries"]}==lock["binaries"]
    else:
        assert not build


def replace(path, *changes):
    body = path.read_text(encoding="utf-8")
    for old, new in changes:
        if body.count(old) != 1:
            raise ValueError((path, old))
        body = body.replace(old, new)
    path.write_bytes(body.encode("utf-8"))


def make(src, out, panel, arms, indices, repeat, rotate, pages, dataset, preheat=None, all_pages=False):
    engine = "bf16" if arms=="A" else "w8a8" if arms in ("B","X","Y","H","O","J","K","h","k") else "portable"
    if not __debug__:
        raise ValueError("Python -O disables required checks")
    if arms in ("r", "R"):
        raise ValueError("Reverse LUT experiments failed qualification. Use offline replay only.")
    assert arms in {"A", "B", "E", "F", "EF", "FE", "X", "Y", "H", "O", "J", "K", "h", "k", "C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W", "T", "U", "Z", "ZU"}
    assert not out.exists() and src.is_dir()
    assert arms not in ("C","M","N","m","n") or preheat
    assert len(indices) == len(set(indices)) and indices and len(indices) % 4 == 0
    assert 0 <= repeat <= len(indices)//4 and 0 <= rotate <= len(indices)//4
    assert not all_pages or (pages and rotate > 0 and dataset=="diagnostic")
    if dataset == "diagnostic":
        subprocess.run([sys.executable, "-B", str(BENCH / "evaluation/holdout_prepare.py"),
                        "--check", str(panel)], check=True)
    metadata = json.loads((panel / "manifest.json").read_bytes())
    assert min(indices) >= 0 and max(indices) < len(metadata["cases"])
    if engine == "portable":
        subprocess.run([sys.executable, "-B", str(BENCH / "check_attention.py"),
                        "before-model"], cwd=src, check=True)
    shutil.copytree(src, out, ignore=shutil.ignore_patterns(
        "__pycache__", "results", "traces", "cache", "*.log", "*.log.*", "*.prof"))
    for name in ("results", "traces", "cache"):
        (out / name).mkdir()
    main = out / ("model_timeline.py" if engine == "portable" else "official/model_timeline_official.py")
    before = sha(main)
    replace(main, ('    engine = LLM(**options)',
                   '    options["worker_extension_cls"] = "study_worker.ResearchWorker"\n'
                   '    engine = LLM(**options)'),
            ("from holdout_runner import evaluate", "from study_run import evaluate"))
    files = {"study_worker.py", "study_run.py"}
    if arms in ("X", "Y", "H", "O", "J", "K", "h", "k"):
        files.add("study_native.py")
        replace(main, ('    engine = LLM(**options)',
                       '    options["worker_cls"] = "study_native.CompositionWorker"\n    engine = LLM(**options)'))
        if arms in ("Y","O","K","h","k"):
            replace(main, ('assert dtype == ("torch.bfloat16" if args.arm == "bf16" else "torch.int8"), native',
                           'assert dtype == "torch.bfloat16" and args.arm == "w8a8", native'))
    if arms in ("C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W"):
        files.add("study_attention.py")
        replace(main, ('"p800_chunk_profile_worker.PackedDecodeWorker"',
                       '"study_attention.CounterfactualWorker"'))
        if arms == "D":
            stable = out/"evaluation/stable_full.py"
            shutil.copyfile(out/"compact_sparse_repair.py", stable)
            replace(stable, ("tl.trans(p.to(tl.bfloat16))", "tl.trans(p.to(tl.float16))"),
                    ("value_tile), p.to(tl.bfloat16)", "value_tile), p.to(tl.float16)"))
    if arms in ("U","Z","ZU","n"):
        import aligned_norm
        norm = aligned_norm.files(ROOT,out,write=True)
    if dataset != "diagnostic":
        files.update(("unseen.py", "lock.json"))
        lock=json.loads((HERE / "lock.json").read_bytes())
        assert sha(panel / "manifest.json")==lock["manifest"]
        assert arms in lock["runs"] and preheat and pages and not (repeat or rotate or all_pages)
        assert sha(preheat / "manifest.json")==lock["preheat_manifest"]
        assert indices==list(range(576))
        for name,checksum in lock["instrumentation"].items():
            assert sha(HERE/name)==checksum,name
    for f in files:
        shutil.copyfile(HERE / f, out / "evaluation" / f)
    cfg = dict(arms=arms, indices=indices, repeat=repeat, rotate=rotate, pages=pages,
               panel=dataset, dataset=sha(panel / "manifest.json"), engine=engine,
               timeline=[before, sha(main)], drivers={k: sha(HERE / k) for k in sorted(files)})
    if arms in ("U","Z","ZU","n"):
        cfg["aligned_norm"] = norm
    cfg["all_pages"] = all_pages
    if preheat is not None:
        subprocess.run([sys.executable, "-B", str(BENCH / "evaluation/holdout_prepare.py"),
                        "--check", str(preheat)], check=True)
        with (preheat / "questions.jsonl").open(encoding="utf-8") as stream:
            prompts = [json.loads(next(stream))[1] for _ in range(8)]
        assert len(prompts) == 8 and all(len(x) == 32768 for x in prompts)
        (out / "preheat.json").write_text(json.dumps(prompts), encoding="utf-8")
        cfg["preheat"] = sha(out / "preheat.json")
    if dataset=="unseen":
        build=json.loads((out/"k640-build.json").read_bytes()) if engine=="portable" else {}
        check_final_driver(cfg,build,lock)
    (out / "study.json").write_text(json.dumps(cfg, sort_keys=True) + "\n", encoding="utf-8")
    print("STAGED", arms, len(indices), sha(out / "study.json"), flush=True)


def select_indices(panel,dataset,start=0,n=None,path=None,full=False):
    # The untouched panel always runs all 576 items under a locked config.
    # Default development runs are small, fixed and page aligned.
    if dataset=="unseen":
        if start or n is not None or path is not None or full:
            raise ValueError("A locked unseen run cannot be subsampled")
        return list(range(576))
    if path is not None:
        if start or n is not None or full:
            raise ValueError("Use one selection method")
        return json.loads(path.read_bytes())
    if n is not None:
        if full or n<=0:
            raise ValueError("Use --n with a positive request count")
        return list(range(start,start+n))
    if full:
        count=len(json.loads((panel/"manifest.json").read_bytes())["cases"])
        return list(range(start,count))
    if start:
        raise ValueError("Supply --n for an explicit start position")
    import dev_panel
    dev_panel.check()
    return dev_panel.ids()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("src", "out", "panel"):
        p.add_argument(k, type=Path)
    p.add_argument("arms")
    p.add_argument("--dataset", default="diagnostic", choices=("diagnostic", "unseen"))
    p.add_argument("--full-diagnostics", action="store_true",help="Replay the archived 384-item diagnosis instead of the standard 48-item screen")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--n", type=int)
    p.add_argument("--ids", help="A JSON file with an ordered vector of question numbers", type=Path)
    p.add_argument("--repeat", type=int, default=0, help="repeat the first N quartets")
    p.add_argument("--rotate", type=int, default=0, help="rotate questions within the first N quartets")
    p.add_argument("--no-pages", action="store_true")
    p.add_argument("--all-pages",action="store_true",help="also evaluate offsets 2 and 3 for rotated cases")
    p.add_argument("--preheat", type=Path, help="Diagnostic panel for unscored natural preheating")
    p.add_argument("--teacher", nargs=2, metavar=("RUN", "ARM"))
    p.add_argument("--rotated-trace",action="store_true",help="Repeat the same teacher sequence one page slot earlier")
    p.add_argument("--page-probe", action="store_true", help="Untimed replay of matched Decode pages")
    p.add_argument("--detail", type=int, nargs="+", default=[])
    p.add_argument("--layers", type=int, nargs="+", default=[0, 45, 47])
    p.add_argument("--match", type=Path)
    p.add_argument("--record-members", action="store_true")
    p.add_argument("--restore-members", type=Path)
    p.add_argument("--cascade",action="store_true",help="Let an injected attention output propagate through the expert block")
    a = p.parse_args()
    ids = select_indices(a.panel,a.dataset,a.start,a.n,a.ids,a.full_diagnostics)
    assert a.dataset=="diagnostic" or not (a.teacher or a.page_probe or a.match or a.detail or a.rotated_trace)
    if a.record_members or a.restore_members:
        assert a.dataset=="diagnostic" and a.teacher and a.cascade and a.match and a.detail
        assert not a.page_probe and not a.rotated_trace
        assert (a.record_members and not a.restore_members and a.arms=="E") or (
            not a.record_members and a.restore_members and a.arms=="F")
    make(a.src.resolve(), a.out.resolve(), a.panel.resolve(), a.arms, ids,
         a.repeat, a.rotate, not a.no_pages, a.dataset, a.preheat, a.all_pages)
    assert not a.rotated_trace or a.page_probe
    if a.page_probe:
        assert a.teacher and a.preheat and a.arms in ("E","F")
        shutil.copyfile(HERE/"decode_pages.py",a.out/"evaluation/decode_pages.py")
        replace(a.out/"model_timeline.py",('"p800_chunk_profile_worker.PackedDecodeWorker"',
                                            '"decode_pages.InspectDecode"'))
    if a.teacher:
        import teacher
        for script in ("trace_hooks.py","teacher.py","membership.py"):
            shutil.copyfile(HERE/script, a.out/"evaluation"/script)
        teacher.setup(a, a.out)


if __name__ == "__main__":
    main()
