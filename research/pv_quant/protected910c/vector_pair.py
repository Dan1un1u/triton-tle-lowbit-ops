"""Run two scheduling variants in a single vLLM engine on the same trajectory.

The original four-way measurement always retains its meaning. This optional
schedule-only study explicitly replaces the unguarded arm with 'trial'. Both
guard and trial protect the identical eight layers. Decode never selects these
objects. Only evidence from completed device tests can supply a trial binary.
"""

import shutil
from pathlib import Path

import guard_policy
import phase_pages

ARMS = ("frozen", "inner16", "trial", "guard")
CASES = (("phase", 32768), ("phase16", 16384))


def validate_source(base, study, ctx, name):
    import carry_study
    import vector_study

    key = f"orbit_{ctx}"
    assert base["completed"] and base["config"]["thresholds"] == "orbit"
    assert base["config"]["standalone_context"] == ctx
    assert base["config"]["mid"] == (ctx == 16384)
    phase_pages.validate(base["config"])
    carry_study.verify(study["config"])
    assert name in study["config"]["vector_study"]
    assert study["config"]["mid"] == (ctx == 16384)
    # Includes both ranks, normal/large/near-threshold inputs, byte equality,
    # repeatability, identical fallbacks, matching frozen and control objects.
    vector_study.proof({key: base, "study": study}, "study", ctx)
    sha = study["sha256"][name]
    assert len(sha) == 64 and sha not in base["sha256"].values()
    return sha


def stage_trial(m, stage, cfg, args, sources, replay, reports):
    assert cfg["outer_eight"] and cfg["thresholds"] == "orbit"
    assert cfg["no_expand"] and not cfg.get("paired_phases")
    guard_policy.checked(cfg)
    spec = {}
    for (tag, ctx), directory, name, source in zip(CASES, args[:2], args[2:], sources):
        root = Path(directory).resolve(strict=True)
        assert reports in root.parents
        study = m.read(root / replay / "report.json")
        base = m.read(source.parent / "report.json")
        sha = validate_source(base, study, ctx, name)
        binary = (root / replay / "input" / (name + ".o")).resolve(strict=True)
        assert root in binary.parents and m.digest(binary) == sha
        dest = stage / (tag + ".o")
        shutil.copyfile(binary, dest)
        assert m.digest(dest) == sha
        spec[tag] = {"sha": sha, "name": name}
    assert len(spec) == 2
    cfg["vector_trial"] = spec
    shutil.copyfile(__file__, stage / "vector_pair.py")


def control_source(cfg, op, ctx):
    """The peer and the selected mixed trial must already share one object."""
    import schedule_peer

    assert cfg["all_documents"] and cfg["route_audit"] and cfg["shadow_guard"]
    assert cfg["outer_eight"] and cfg["thresholds"] == "orbit"
    name = schedule_peer.validate(op["config"], ctx)
    assert op["completed"] and set(op["ranks"]) == {"0", "1"}
    mid = ctx == 16384
    trial = cfg["vector_trial"]["phase16" if mid else "phase"]
    assert trial == {"name": name, "sha": op["sha256"]["pv8"]}
    sha = op["sha256"]["inner16"]
    assert len(sha) == 64 and sha not in (
        trial["sha"],
        cfg["inner_mid_sha" if mid else "inner_sha"],
    )
    for key in ("threshold_sha256", "page_source", "threshold_source"):
        assert op["config"][key] == cfg[key]
    for row in op["ranks"].values():
        for case in ("normal", "stress", "boundary"):
            proof = row[case]["inner16"]
            assert (
                proof["same_v2"] and proof["rejection_exact"] and not proof["flag_diff"]
            )
    return sha


def stage_peers(m, stage, cfg, paths, replay, reports):
    """Load rescheduled floating PV only in untimed document passes."""
    peer = {}
    for (tag, ctx), raw in zip((("peer", 32768), ("peer16", 16384)), paths):
        root = Path(raw).resolve(strict=True)
        assert reports in root.parents
        source = (root / replay / "input" / "inner16.o").resolve(strict=True)
        assert root in source.parents
        sha = control_source(cfg, m.read(root / replay / "report.json"), ctx)
        assert m.digest(source) == sha
        target = stage / (tag + ".o")
        shutil.copyfile(source, target)
        assert m.digest(target) == sha
        peer[tag] = sha
    assert set(peer) == {"peer", "peer16"}
    cfg["peer_control"] = peer


def patch_peers(m, path):
    old = '        binaries["phase16"] = Path("/mid-ab/phase16.o")'
    m.replace_once(
        path,
        old,
        old + '\n        binaries["peer"] = Path("/mid-ab/peer.o")'
        '\n        binaries["peer16"] = Path("/mid-ab/peer16.o")',
    )


def patch(m, bench, dispatcher):
    """Keep the normal audit of all 144 calls, including the final layer."""
    m.replace_once(
        dispatcher,
        "live_probe.MODE not in ('int8','inner16','guard')",
        "live_probe.MODE not in ('trial','inner16','guard')",
    )
    m.replace_once(
        bench,
        '("pv-int8-","pv-inner16-","pv-guard-")',
        '("pv-trial-","pv-inner16-","pv-guard-")',
    )
    text = bench.read_text()
    old = 'label.startswith(("pv-inner16-", "pv-guard-"))'
    assert text.count(old) == 3
    bench.write_text(
        text.replace(old, 'label.startswith(("pv-inner16-", "pv-guard-", "pv-trial-"))')
    )
    m.replace_once(
        bench,
        'modes = ("frozen","inner16","int8","guard")',
        "import vector_pair\n    modes = vector_pair.ARMS",
    )
    old = next(
        line
        for line in text.splitlines()
        if "assert all(h==(pv_cfg['control_sha']" in line
    )
    assert "i in pv_cfg['float_layers']" in old
    m.replace_once(
        bench,
        old,
        "            assert all(h==vector_pair.expected(pv_cfg,mode,i,c) for i,c,h in s['hits'])",
    )


def expected(cfg, mode, layer, ctx):
    if ctx not in (16384, 24576, 32768) or mode not in (
        "shadow",
        "inner16",
        "trial",
        "guard",
    ):
        raise ValueError("unexpected Vector scheduling arm")
    mid = ctx == 16384
    if mode == "inner16" or (mode != "shadow" and layer in cfg["float_layers"]):
        return cfg["inner_mid_sha" if mid else "inner_sha"]
    if mode == "trial":
        return cfg["vector_trial"]["phase16" if mid else "phase"]["sha"]
    return cfg["mid_sha" if mid else "sha"]


def compare(shared, call, buf, context, *, floating=False):
    """Run adjacent to the original untimed shadow call, with identical pages."""
    import torch

    tag = ("peer" if floating else "phase") + ("16" if context == 16384 else "")
    trial = torch.empty_like(buf)
    # Avoid leaving an unwritten region equal by virtue of allocation reuse.
    trial.fill_(float("nan"))
    before = shared.links[tag].launches
    call(tag, trial, True)
    assert shared.links[tag].launches == before + 1
    flags = shared.reject_flags.cpu().bool().clone()
    return trial, flags, shared.binary_ids[tag]


def exact(a, flags, b, other):
    """Use integer views to expose even signed zero discrepancies."""
    import torch

    assert a.dtype == b.dtype == torch.bfloat16 and a.shape == b.shape
    assert a.data_ptr() != b.data_ptr()
    x = a.contiguous().view(torch.int16)
    y = b.contiguous().view(torch.int16)
    assert torch.equal(x, y), "Vector trial changed an output bit"
    assert torch.equal(flags, other), "Vector trial changed a fallback bit"


def check_pair(cfg, proofs):
    """Recover evidence for each trial call on non-guarded layers only."""
    assert cfg["outer_eight"] and cfg["thresholds"] == "orbit"
    assert sorted(p["rank"] for p in proofs) == [0, 1]
    layers = guard_policy.checked(cfg)
    pairs, protected = set(), set()
    for worker in proofs:
        for check in worker["checks"]:
            i, ctx = check["layer"], check["context"]
            if i in layers:
                assert "vector_equal" not in check
                if cfg.get("peer_control"):
                    tag = "peer16" if ctx == 16384 else "peer"
                    assert check.get("peer_equal") == cfg["peer_control"][tag]
                    protected.add((worker["rank"], i, ctx))
                else:
                    assert "peer_equal" not in check
            else:
                assert "peer_equal" not in check
                assert check["vector_equal"] == expected(cfg, "trial", i, ctx)
                pairs.add((worker["rank"], i, ctx))
    if cfg.get("peer_control"):
        assert protected == {
            (rank, layer, ctx)
            for rank in (0, 1)
            for layer in layers
            for ctx in (16384, 24576, 32768)
        }
    assert len(pairs) == 2 * 40 * 3
    return len(pairs)
