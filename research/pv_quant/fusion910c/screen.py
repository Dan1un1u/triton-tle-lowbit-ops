"""Compare alternative 910C graph replays on the same frozen input and die."""
import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import variants

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent / 'protected910c'))
import run  # noqa: E402


def folder(anchor):
    if anchor.parent != run.REPORTS or not anchor.name.startswith("quant-attention-resume-pv-"):
        raise ValueError("Expected an independent B replay under reports")
    root = Path(tempfile.mkdtemp(prefix="quant-attention-resume-pv-", dir=run.REPORTS))
    for p in run.FROZEN.iterdir():
        if p.is_dir() and p.name not in (run.BUILD, run.REPLAY):
            (root / p.name).symlink_to(p, target_is_directory=True)
    return root


def binary(anchor, name):
    root = folder(anchor)
    print("VARIANT", name, root, flush=True)
    build = root / run.BUILD
    src = build / "input"
    shutil.copytree(anchor / run.BUILD / "input", src)
    variants.apply(src, name)
    subprocess.run(["bash", str(src / run.SCRIPT), str(root), str(build)], check=True)
    (build / "driver.status").write_text("0\n")
    return build / "paged-int8-pv.o"


def prepare(args):
    anchor = args.anchor.resolve(strict=True)
    replay = anchor / run.REPLAY
    rec = json.loads((replay / "report.json").read_bytes())
    cfg = rec["config"]
    assert rec["completed"] and cfg["private"] and cfg["board"] == args.board
    assert cfg["advance_tiles"] and cfg["thresholds"] == "orbit" and not cfg["diagnose"]
    assert cfg["standalone_context"] and cfg["names"] == ["pv8","inner16","prior8","prior16"]
    assert all(rec["sha256"][n] == run.digest(replay / f"input/{n}.o") for n in cfg["names"])
    assert run.digest(replay / "input/sweep_device.py") == run.digest(run.HERE / "sweep_device.py")
    assert rec["sha256"]["pv8"] == run.digest(anchor / run.BUILD / "paged-int8-pv.o")
    assert 0 < len(args.names) <= 20 and len(set(args.names)) == len(args.names)
    probes = any("no-" in name for name in args.names)
    if probes and not args.cost_probes:
        raise ValueError("Diagnostics require --cost-probes and must not be used for model scoring")
    binaries = {}
    wide_ids = []
    for i,name in enumerate(args.names):
        parent=anchor
        if {"wide","tile8"}.intersection(name.split("+")):
            assert not cfg["wide"] and args.wide_source
            parent=args.wide_source.resolve(strict=True)
            wide_data=json.loads((parent/run.REPLAY/"report.json").read_bytes())
            assert wide_data["completed"] and wide_data["config"]["board"]==args.board
            assert wide_data["config"]["wide"] and wide_data["config"]["overlap"]
            assert wide_data["config"]["thresholds"]=="orbit"
            assert run.digest(parent/run.BUILD/"paged-int8-pv.o")==wide_data["sha256"]["pv8"]
            if "wide" in name.split("+"):
                wide_ids.append(f"var{i}")
        binaries[name] = binary(parent, name)
    root = folder(anchor)
    (root / run.BUILD).symlink_to(anchor / run.BUILD, target_is_directory=True)
    stage = root / run.REPLAY / "input"
    shutil.copytree(replay / "input", stage)
    cfg["cost_probes"] = probes
    cfg.pop("layer_order")
    cfg.pop("order_source")
    cfg.update(advance_tiles=False, rounds=args.rounds, names=["pv8","inner16"],
               profile=["pv8","inner16"] if args.profile else [],
               vendor=args.vendor, ready=args.ready, export=args.export, variants={},
               fusion_anchor=anchor.name, fusion_source=run.digest(HERE / "variants.py"))
    for i,(name, obj) in enumerate(binaries.items()):
        label = f"var{i}"
        shutil.copyfile(obj, stage / f"{label}.o")
        cfg["names"].append(label)
        cfg["variants"][label] = dict(name=name, root=obj.parent.parent.name,
                                      sha=run.digest(obj))
        if args.profile:
            cfg["profile"].append(label)
    if any("center" in name.split("+") for name in args.names):
        if any("native" in n.split("+") for n in args.names):
            assert args.edge_pack
            obj=args.edge_pack/"pack_edges.o"
            code,sha=[line.split()[0] for line in (args.edge_pack/"pack.sha256").read_text().splitlines()]
            assert code==run.digest(HERE/"pack_edges.cce") and sha==run.digest(obj)
            cfg["pack_native"]=dict(source=code,binary=sha,runtime=run.digest(HERE/"edge_runtime.py"))
            shutil.copyfile(obj,stage/obj.name)
            shutil.copyfile(HERE/"edge_runtime.py",stage/"edge_runtime.py")
            if any("prefix" in n.split("+") for n in args.names):
                lib=args.edge_pack/"sum_prefix.o"
                code,sha=[line.split()[0] for line in (args.edge_pack/"prefix.sha256").read_text().splitlines()]
                assert code==run.digest(HERE/"sum_prefix.cce") and sha==run.digest(lib)
                cfg["prefix_native"]=dict(source=code,binary=sha)
                shutil.copyfile(lib,stage/lib.name)
        patch_center(stage, cfg)
    if any({"vfast","vpack"}.intersection(n.split("+")) for n in args.names):
        assert not any("center" in n for n in args.names)
        init_pack(stage,cfg)
    if wide_ids:
        p=stage/"sweep_device.py"
        cfg["wide_variants"] = wide_ids
        run.replace(p,'c.bind(shared.links[name], wide=WIDE and name != "narrow")',
                    'c.bind(shared.links[name], wide=name in CFG["wide_variants"])')
        run.replace(p,'ref = "f16" if WIDE and name != "narrow" else "s8"',
                    'ref = "f16" if name in CFG["wide_variants"] else "s8"')
        run.replace(p,'    if WIDE:\n        bins["f16"]', '    if CFG.get("wide_variants"):\n        bins["f16"]')
        # Compare guard flags with the same QK handoff format. 'stats' still
        # compares all outputs with S8 to make the contract change visible.
    if args.pipe_graph:
        run.replace(stage / "sweep_device.py",
                    '("direct", direct, "PipeUtilization"),',
                    '("pipe_graph", captured[name], "PipeUtilization"),')
    if args.fast:
        cfg["ranks"] = [0]
    # Compare actual BF16 results to B even when the candidate changes the math.
    hook = '    times = graph_samples(captured, CFG["rounds"])'
    run.replace(stage / "sweep_device.py", hook, """
    for variant in CFG["variants"]:
        item = record["stats"][variant]
        item["same_as_b"] = torch.equal(verified[variant], verified["pv8"])
        item["diff_from_b"] = err(verified[variant], verified["pv8"])
""" + hook)
    if any(token in {"compact","writefirst","premerge","postmerge","presum","postsum"}
           or token.startswith(("rows","pad","limit")) for name in args.names for token in name.split("+")):
        assert args.export and not probes
        target = stage / "sweep_device.py"
        run.replace(target, '                if case == "normal":', """
                from hashlib import sha256 as _digest
                details[name]["bits"]=_digest(result.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                details[name]["mask_bits"]=_digest(flags.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                if case == "normal":""")
    if any("limit68" in name.split("+") for name in args.names):
        import upper_mass
        import shared_fix
        shared = tuple(args.names)==shared_fix.NAMES
        assert shared or (len(args.names)==2 and args.names[1]==args.names[0]+"+limit68")
        upper_mass.install_sweep(run,stage/"sweep_device.py", compare_limits=not shared)
    if any(name.split("+")[-1] in ("scale512","shared512","early64","earlyset","early512")
           for name in args.names):
        import shared_fix
        assert tuple(args.names)==shared_fix.NAMES and args.ready and args.export
    cfg["device_source"] = run.digest(stage / "sweep_device.py")
    (stage / "sweep.json").write_text(json.dumps(cfg))
    return root


def patch_center(stage, cfg):
    src = HERE / "offset_runtime.py"
    shutil.copyfile(src, stage / src.name)
    cfg["offset_source"] = run.digest(src)
    pack = HERE / "residual_pack.py"
    shutil.copyfile(pack,stage/pack.name)
    cfg["residual_source"] = run.digest(pack)
    p = stage / "sweep_device.py"
    run.replace(p, """            c = centers[name] = Center(cache[1], scales[1], v)
            if CFG.get("thresholds"):""", """            plan = CFG["variants"].get(name, {}).get("name","").split("+")
            centered = "center" in plan
            if centered:
                from offset_runtime import Center
                pack_sizes = [int(k[4:]) for k in plan if k.startswith("fast") and k[4:].isdigit()]
                if "native" in plan:
                    import edge_runtime
                    implementation = edge_runtime.Prefix if "prefix" in plan else edge_runtime.Center
                    c = centers[name] = implementation(cache[1],scales[1],v)
                    mark = (CONTEXT-8192)//512
                    c.storage[mark:mark+16].zero_()
                    c.half[2*mark:2*mark+32].zero_()
                    c.write(CONTEXT-8192,CONTEXT)
                elif pack_sizes:
                    from residual_pack import Center as Packed
                    (size,) = pack_sizes
                    c = centers[name] = Packed(cache[1],scales[1],v,size)
                else:
                    c = centers[name] = Center(cache[1], scales[1], v, bias="r7" not in plan)
            else:
                c = centers[name] = Center(cache[1], scales[1], v)
            if CFG.get("thresholds") and not centered:""")
    run.replace(p, """            expected = vc
            actual_center""", """            expected = vc
            if centered:
                refc = (vc[:8192].float().mean(0)*15/16).round()
                expected = (vc.float()-refc).clamp(-128,127).to(torch.int8)
                assert torch.equal(c.packed.cpu().view(torch.float32)[:,64:],refc*sv.float())
                assert torch.equal(c.packed.cpu()[:,:128],sv)
            actual_center""")
    run.replace(p, "            assert c.bias_out.cpu().equal(",
                '            assert (centered and "r7" in plan) or c.bias_out.cpu().equal(')
    run.replace(p, "assert (half.float() * 512).equal(vc.float())",
                "assert (half.float() * 512).equal(vc.float()-refc)")


def init_pack(stage,cfg):
    file=HERE/"transpose_runtime.py"
    shutil.copyfile(file,stage/file.name)
    cfg["v_stage"]=run.digest(file)
    p=stage/"sweep_device.py"
    run.replace(p,"            c = centers[name] = Center(cache[1], scales[1], v)", """
            recipe=CFG["variants"].get(name, {}).get("name","").split("+")
            swapped="vfast" in recipe
            repacked=swapped or "vpack" in recipe
            if repacked:
                import transpose_runtime
                c = centers[name] = transpose_runtime.Center(cache[1],scales[1],v,swapped)
            else:
                c = centers[name] = Center(cache[1], scales[1], v)""")
    run.replace(p,"            actual_codes = compact_codes(c.storage)",
                "            actual_codes = c.unpack() if repacked else compact_codes(c.storage)")


def run_job(root):
    print("REPLAY", root, flush=True)
    replay = root / run.REPLAY
    cmd = replay / "input/run-replay.sh"
    assert not (replay / "report.json").exists()
    subprocess.run(["bash", str(cmd), str(root)], check=True)
    rec = json.loads((replay / "report.json").read_bytes())
    assert rec["completed"] and rec["config"]["variants"]
    for n, item in rec["config"]["variants"].items():
        assert rec["sha256"][n] == item["sha"]
    for key,r in rec["ranks"].items():
        for n,item in r["stats"].items():
            name = rec["config"]["variants"].get(n, {"name":n})["name"]
            delta = statistics.median(a-b for a,b in zip(r["times"]["pv8"], r["times"][n]))
            check = r.get("normal", {}).get(n)
            local_error = (f"{100*check['error']['l2']:.4f}% vs {check['reference']}"
                           if check is not None else "n/a")
            print(key, name, round(item["ms"],4), "saved_vs_B_us", round(1000*delta,2),
                  "PV_L2_same_score", local_error,
                  "legacy_C8_L2_pct", round(100*item["l2"],4),
                  "bitwise_B", item.get("same_as_b", "-"),
                  "flags", item["rejects"], flush=True)
    print("RESULT", replay / "report.json", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("anchor", type=Path)
    cli.add_argument("names", nargs="+")
    cli.add_argument("--board", type=int, required=True)
    cli.add_argument("--rounds", type=int, default=40, choices=range(1,101), metavar="N")
    for opt in ("profile","fast","vendor","ready","pipe-graph","export","build-only"):
        cli.add_argument("--"+opt,action="store_true")
    cli.add_argument("--cost-probes",action="store_true")
    cli.add_argument("--wide-source",type=Path)
    cli.add_argument("--edge-pack",type=Path)
    args = cli.parse_args()
    root = prepare(args)
    print("STAGED", root, flush=True)
    if not args.build_only:
        run_job(root)


if __name__ == "__main__":
    if not __debug__:
        sys.exit("Run without -O")
    main()
