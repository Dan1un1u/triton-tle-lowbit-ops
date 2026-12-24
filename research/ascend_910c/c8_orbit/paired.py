"""Stage a research-only crossover from an already validated bound timing overlay."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from zw_schedule import once

BASE = "f62af85033c741b9819c0de4fba492ef1813218829ace52d7b663c4d67ba3414"
CAND = "6592cdc84f13fea26a3470692333392fddc04efe224bae0f19ca4cf2f065e71b"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(data, panel, mode, proofs):
    assert mode in ("reproduce", "develop")
    original = BASE if mode == "reproduce" else CAND
    candidate = digest(panel / "input/var1.o")
    assert data["sha256"]["var0"] == digest(panel / "input/var0.o") == original
    assert data["sha256"]["var1"] == candidate
    if mode == "reproduce":
        assert candidate == CAND
    elif candidate == original:
        raise ValueError("Unchanged kernel. Edit candidate/ or use reproduce.")
    for rank in (0, 1):
        check = json.loads((proofs / f"graph68-r{rank}.json").read_text())
        assert check["rank"] == rank and check["sha"] == candidate
        assert check["context"] == 32768 and check["elements"] == 8192 * 16 * 128
        assert 0 <= check["l2"] < 0.01 and check["panel"] == digest(
            panel / "report.json"
        )
    return original, candidate


def stage(config, panel, board, mode, proofs):
    import orbit_board

    source = config.parent
    original = source.parent.parent
    cfg = json.loads(config.read_text())
    data = json.loads((panel / "report.json").read_text())
    assert data["completed"] and data["config"]["board"] == board
    assert data["config"]["standalone_context"] == 32768
    assert set(data["ranks"]) == {"0", "1"}
    assert cfg["calls_expected"]["guard"] == {"control16": 24, "pv16": 12, "mix16": 108}
    assert cfg["mass_limits"]["wide"]["sha"] == digest(source / "mix16.o") == BASE
    baseline, candidate = verify(data, panel, mode, proofs)
    for rank, r in data["ranks"].items():
        for name in ("normal", "stress", "boundary"):
            x, y = (r[name][k] for k in ("var0", "var1"))
            assert (x["bits"], x["mask_bits"]) == (y["bits"], y["mask_bits"])
            assert (
                x["flag_diff"]
                == y["flag_diff"]
                == ({"0": 160, "1": 128}[rank] if name == "boundary" else 0)
                and y["rejection_exact"]
                and y["error"]["l2"] < 0.01
            )
        assert r["stats"]["var1"]["repeat"]
    root = Path(
        tempfile.mkdtemp(prefix="quant-attention-resume-zw-", dir=original.parent)
    )
    for entry in original.iterdir():
        if entry.is_symlink():
            (root / entry.name).symlink_to(entry.resolve(strict=True))
        elif entry.name in ("prefill-fixpipe", "swiglu-prefill-tile32"):
            shutil.copytree(entry, root / entry.name)
    model = root / source.parent.name
    model.mkdir()
    (model / "trajectory").symlink_to(
        (source.parent / "trajectory").resolve(strict=True)
    )
    (model / "w8a8").mkdir()
    out = model / source.name
    shutil.copytree(source, out)
    assert cfg["board"] == data["config"]["template_board"] == orbit_board.anchor()
    orbit_board.bind(out, cfg["board"], board, model=True)
    cfg["board"] = board
    assert (
        f"ASCEND_VISIBLE_DEVICES={2 * board},{2 * board + 1} "
        in (out / "run.sh").read_text()
    )
    if mode == "develop":
        shutil.copyfile(panel / "input/var0.o", out / "mix16.o")
        for entry in cfg["fusion_policy"]["series"].values():
            assert entry["binary"] == "mix16" and entry["sha"] == BASE
            entry["sha"] = baseline
        cfg["mass_limits"]["wide"]["sha"] = baseline
    shutil.copyfile(panel / "input/var1.o", out / "mixZ16.o")
    assert digest(out / "mix16.o") == baseline and digest(out / "mixZ16.o") == candidate
    cfg["fusion_policy"]["buffers"]["mixZ16"] = "prefix"
    cfg["schedule_ab"] = dict(
        parent=digest(config),
        template_board=orbit_board.anchor(),
        panel=digest(panel / "report.json"),
        candidate=candidate,
        original=baseline,
        workflow=mode,
        board=board,
        mode="bound-schedule-only",
    )

    def edit(file, old, new):
        p = out / file
        p.write_text(once(p.read_text(), old, new))

    link = '        binaries["mix16"] = Path("/mid-ab/mix16.o")'
    edit(
        "c8_live_joint.py",
        link,
        link + '\n        binaries["mixZ16"] = Path("/mid-ab/mixZ16.o")',
    )
    edit(
        "layer_plan.py",
        '            return plan["series"][str(context)]["binary"]',
        """            return "mixZ16" if cfg.get("use_zw") else plan["series"][str(context)]["binary"]""",
    )
    edit(
        "layer_plan.py",
        '    if chosen.startswith("mix"):',
        """    if chosen=="mixZ16":
        return cfg["schedule_ab"]["candidate"]
    if chosen.startswith("mix"):""",
    )
    edit(
        "live_probe.py",
        "    candidate = shared.reject_flags.cpu().bool()",
        """    candidate = shared.reject_flags.cpu().bool().clone()
    # Compare in this same layer before any downstream operation changes inputs.
    peer = "mixZ16" if custom=="mix16" else custom
    alt = torch.empty_like(buf)
    prior = shared.links[peer].launches
    call(peer, alt, True)
    assert shared.links[peer].launches == prior + 1
    equal = torch.equal(buf.contiguous().view(torch.uint8),alt.contiguous().view(torch.uint8))
    masks = torch.equal(candidate,shared.reject_flags.cpu().bool())
    assert equal and masks,(layer,context,custom,peer,equal,masks)""",
    )
    edit(
        "live_probe.py",
        "    CHECKS.append(row)",
        """    row["paired_equal"]=equal
    row["mask_equal"]=masks
    row["peer"]=shared.binary_ids[peer]
    CHECKS.append(row)""",
    )
    bench = "bench_c8_vllm_32k.py"
    edit(
        bench,
        "    def flagos_select_pv(self, mode):",
        "    def flagos_select_pv(self, mode, zw=False):",
    )
    edit(
        bench,
        "        live_probe.select(mode)",
        """        live_probe.CFG["use_zw"] = zw
        live_probe.select(mode)""",
    )
    edit(
        bench,
        """    enable(engine, 'flagos_select_pv','shadow')
    run(candidate,'pv-shadow')
    report['pv_shadow'] = validate('shadow')""",
        """    report["schedule_ab"]=pv_cfg["schedule_ab"]
    pv_cfg["use_zw"]=False
    enable(engine, 'flagos_select_pv','shadow',False)
    run(candidate,'pv-shadow')
    report["pv_shadow"] = validate("shadow")
    a=[r for w in report["pv_shadow"] for r in w["checks"]]
    assert len(a)==288 and all(r["paired_equal"] and r["mask_equal"] for r in a)
    assert sum(r["peer"]==pv_cfg["schedule_ab"]["candidate"] for r in a)==216
    print("ZW_EXACT",len(a),flush=True)""",
    )
    edit(
        bench,
        '        enable(engine,"flagos_select_pv",mode)',
        """        pv_cfg["use_zw"]="-zw-" in label
        enable(engine,"flagos_select_pv",mode,pv_cfg["use_zw"])""",
    )
    s = (out / bench).read_text()
    a = s.index("    for mode in modes:\n        call(mode,")
    b = s.index('    report["kv_after"]', a)
    edit(
        bench,
        s[a:b],
        """    call("guard","pv-guard-base-audit",audit=True)
    call("guard","pv-guard-zw-audit",audit=True)
    for target,count in (("warmups",warmups),("samples",rounds),("free_output",6)):
        report[target]=[]
        for i in range(count):
            order=("base","zw") if i%2==0 else ("zw","base")
            pair={"order":order}
            for arm in order:
                pair[arm]=call("guard",f"pv-guard-{arm}-{target}-{i}",free=target=="free_output")
            report[target].append(pair)
            write(output,report)
            assert pair["base"]["output_token_sha256"]==pair["zw"]["output_token_sha256"]
            print("ZW_PAIR",target,i,[pair[x]["prefill_s"] for x in ("base","zw")],flush=True)
""",
    )
    for p in out.glob("*.py"):
        compile(p.read_bytes(), str(p), "exec")
    cfg["fusion"]["staged"] = {p.name: digest(p) for p in sorted(out.glob("*.py"))}
    (out / "pv_config.json").write_text(json.dumps(cfg, indent=2))
    print(root)


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("config", type=Path)
    cli.add_argument("panel", type=Path)
    cli.add_argument("board", type=int)
    cli.add_argument("mode", choices=["reproduce", "develop"])
    cli.add_argument("proofs", type=Path)
    opt = cli.parse_args()
    stage(
        opt.config.resolve(strict=True),
        opt.panel.resolve(strict=True),
        opt.board,
        opt.mode,
        opt.proofs,
    )
