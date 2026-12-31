"""Create one unmodified-model control with counters in a new directory."""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import shutil
import sys
import tempfile
import orbit_board
from prepare_moe import once, panel_files, add_panel, digest, HERE

CONTROL = "c8-decode-host-reference-v1"
DRIVER = "bench_fixed_decode_bf16.py"
FROZEN = {
    DRIVER:"e0c53b216a0ee5b0c6aa4f6559fcfd8de808e7bd9cb42f1f12cfa5f255f42ffd",
    "e2e_bench_common.py":"3a2170adaadc02c741ff52331ec617359376c59f86e2bbac3dd4bf20ec971f4c",
    "run.sh":"1d362644dd989d4b2f566c3cec5c097d4d40915d0fde1b9b08632471dda01c35",
}
MEMORY = """
    def moe_memory(self, reset=False):
        import torch
        if reset:
            torch.npu.reset_peak_memory_stats()
        return [self.rank,torch.npu.max_memory_allocated(),torch.npu.max_memory_reserved()]
"""
BF = """
    from moe_panel import controls
    import json
    spec = json.loads((Path(__file__).parent / "moe_panel.json").read_bytes())
    def status():
        stats = sorted(engine.collective_rpc("document_counter",timeout=60))
        assert [s[0] for s in stats]==[0,1]
        return [s[1] for s in stats]
    assert phase=="after" and config["graph"]=="FULL_DECODE_ONLY"
    replay = FixedRequestReplay(engine, config)
    report = dict(completed=False,setup=config,physical_devices=spec["dies"],samples=[],
                  trajectory_sha256=replay.sha256,arm="bf16")
    for i in range(spec["fixed"]+2):
        prior = status()
        row, _ = replay.call(partial(request, engine, ids, sampler, arm, f"fixed-{i}"))
        row["replays"] = [a-b for a,b in zip(status(),prior)]
        assert row["replays"] == [127,127]
        if i>=2:
            report["samples"].append(row)
    write(output,report)
    report["evaluation"] = controls(engine,sampler,arm,request,status)
    report["completed"] = True
    write(output,report)
"""

def prepare(args):
    sys.path.insert(0,str(args.fusion))
    import workload
    import native
    src = args.template / CONTROL / "bf16-input"
    assert args.arm in ("bf16","w8a8")
    for filename, pin in FROZEN.items():
        if digest(src/filename) != pin:
            raise ValueError(filename)
    root = Path(tempfile.mkdtemp(dir=args.template.parent, prefix="quant-attention-resume-moe-control-"))
    for name in ("tle-e2e-decode-profile-input", "cann-moe-decode-prefix-vllm-input"):
        (root/name).symlink_to((args.template/name).resolve(strict=True))
    model = root / CONTROL
    model.mkdir()
    dest = model / "bf16-input"
    shutil.copytree(src,dest)
    (model/"trajectory").symlink_to((src.parent/"trajectory").resolve(strict=True))
    spec = panel_files(args.panel, dest, args.first, args.count, args.reverse)
    dies = orbit_board.dies(args.board)
    spec.update(board=args.board,dies=dies,arm=args.arm,fixed=args.fixed)
    meta = dest/"moe_panel.json"
    meta.write_text(json.dumps(spec,indent=2))
    shutil.copyfile(HERE/"moe_panel.py",dest/"moe_panel.py")
    shell = (dest/"run.sh").read_text()
    for left,right in (
        ("logs/ascend-baselines.lock",f"logs/pv-private-board-{args.board}.lock"),
        ("proc-mem -i 1 ",f"proc-mem -i {args.board} "),
        ("ASCEND_VISIBLE_DEVICES=2,3 ",f"ASCEND_VISIBLE_DEVICES={dies[0]},{dies[1]} "),
        ("flock -w 1600 9","flock -n 9"),
        ("20s 1800s docker run","20s 6200s docker run")):
        shell = once(shell,left,right)
    if args.arm=="bf16":
        driver = dest/DRIVER
        source = once(driver.read_text(),"    pass",workload.BF_COUNTER+MEMORY)
        body = workload.insert(source,'    if phase == "before":',"if __name__",BF)
    else:
        files = args.assets/"native1"/"short"
        native.verify(files,"short")
        for name in ("native_w8.py","paired_tasks.py"):
            shutil.copyfile(files/name,dest/name)
        driver = dest/"native_w8.py"
        body = driver.read_text()
        methods = "\n".join(("    "+line if line else line) for line in MEMORY.splitlines())
        body = once(body,"        def pv_metrics(self):",methods+"\n        def pv_metrics(self):")
        body = once(body,"    for index in range(18):",f"    for index in range({args.fixed+2}):")
        body = workload.insert(body,'    for block in data["batches"]:',
            '    assert data["identity"]["backend"] == inspect_native()',
            '    from moe_panel import controls\n    data["evaluation"] = controls(engine,sampler,"w8a8",request,status)')
        (dest/"batches.json").write_text(json.dumps(dict(board=args.board,blocks=[])))
        shell = once(shell,"FLAGOS_DECODE_ARM=bf16 ","FLAGOS_DECODE_ARM=w8a8 ")
        shell = once(shell,'/variant/bench_fixed_decode_bf16.py /result/bf16.json "$FLAGOS_FIXED_PHASE"',
                     '/variant/native_w8.py --worker /result/bf16.json')
    compile(body,driver.name,"exec")
    driver.write_text(body)
    (dest/"run.sh").write_text(shell)
    proof = dict(board=args.board,dies=dies,arm=args.arm,source=FROZEN,runner=driver.name,
                 staged={x.name:digest(x) for x in dest.iterdir() if x.is_file()})
    (model/"control.json").write_text(json.dumps(proof,indent=2))
    return root


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("template",type=Path)
    p.add_argument("fusion",type=Path)
    p.add_argument("assets",type=Path)
    p.add_argument("arm",choices=("bf16","w8a8"))
    p.add_argument("--board",type=int,required=True,choices=range(8))
    p.add_argument("--fixed",type=int,default=12)
    add_panel(p)
    print(prepare(p.parse_args()))
