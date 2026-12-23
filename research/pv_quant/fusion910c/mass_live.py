"""Bind only the screened FP32 mass threshold. Keep both old handoffs and Decode."""

from pathlib import Path
import json
import shutil

from upper_mass import BASE, verify
from dispatch import REPLAY
from tables import VALUE
import workload

# Choose the Handoff object per request. The untimed shadow and the ordinary
# guard path both use the new limit. The old object is retained for crossover.
SETTER = """
    def flagos_choose_mass(self,key):
        import live_probe
        config=live_probe.CFG
        assert key in ("wide","legacy")
        which=config["mass_limits"][key]
        for rec in config["fusion_policy"]["series"].values():
            rec.update(binary=which["binary"],sha=which["sha"])
        return self.rank
"""

CROSS = """
    def choose_mass(key):
        choice=pv_cfg["mass_limits"][key]
        enable(engine,"flagos_choose_mass",key)
        for rec in pv_cfg["fusion_policy"]["series"].values():
            rec.update(binary=choice["binary"],sha=choice["sha"])
    report["matched_mass"]=[]
    # The old kernel is used for the first measurement in 8/16 cases per
    # task; reversing prompt order also reverses this order for each input.
    arms=["legacy","wide"]
    try:
        for name in arms+arms[::-1]:
            choose_mass(name)
            call("guard",f"pv-guard-setup-{name}",free=True)
        for i,(ds,key,ids) in enumerate(prompts):
            assert key==token_hash(ids)
            order=arms if (i//4+i%4+int(spec["direction"]=="reverse"))%2==0 else arms[::-1]
            pair=dict(task=ds,input_sha=key,order=order)
            for name in order:
                choose_mass(name)
                row=call("guard",f"pv-guard-document-{i}-{name}",free=True)
                assert not row["fixed_decode_workers"] and row["decode_graph_replays"]==127
                pair[name]=row
            report["matched_mass"].append(pair)
            report["multi"].append(dict(task=ds,input_sha=key,metrics=pair["wide"]))
            choose_mass("wide")
            if (i+1)%8==0:
                print("MASS_DOCUMENTS",i+1,flush=True)
                write(output,report)
    finally:
        choose_mass("wide")
"""


def certify(m, stage, cfg, opt):
    policy = cfg["fusion_policy"]
    assert policy["fp16_scores"] and cfg["fixed_kv"]["scales"][1] == VALUE
    assert m.digest(stage / "dev_scale.json") == VALUE
    rows = json.loads((stage / "dev_scale.json").read_bytes())["rows"]
    # For each newly accepted row a bound on |PV partial| is max_finite(FP16).
    # Also check that the requested scale cap holds for all loaded layers.
    assert len(rows) == 2 and all(len(rank) == 48 for rank in rows)
    vals = [
        x for rank in rows for layer in rank for head in layer["values"] for x in head
    ]
    assert len(vals) == 2 * 48 * 2 * 128 and 0 < min(vals) <= max(vals) <= 16
    old = m.digest(stage / "mix16.o")
    evidence = []
    new = set()
    for context, d in zip((16384, 24576, 32768), opt.mass_panels):
        path = Path(d).resolve(strict=True)
        assert path.parent == opt.mid.resolve(strict=True).parent
        record = verify(path)
        assert record["context"] == context and record["board"] == opt.board
        entry = policy["series"][str(context)]
        assert record["original"] == old == entry["sha"] and entry["recipe"] == BASE
        assert entry["binary"] == "mix16"
        assert record["candidate"] != old
        obj = path / REPLAY / "input" / "var1.o"
        assert m.digest(obj) == record["candidate"]
        new.add(record["candidate"])
        for z in record["ranks"].values():
            regular = z["cases"]["normal"]
            assert 0 <= regular["new_l2"] < 0.01
            assert all(t["unchanged_bits"] for t in z["cases"].values())
        evidence.append(record["source"])
    assert len(new) == 1 and len(set(evidence)) == 3
    (sha,) = new
    return old, sha, obj, evidence


def paired_timeout(m, stage, large):
    # 256 prompts times two arms exceed the 1000 s single-arm budget.
    # Only extend the private paired launcher, never the model/graph settings.
    if large:
        m.replace_once(
            stage / "run.sh", "20s 1000s docker run", "20s 2400s docker run"
        )


def install(m, stage, bench, cfg, opt):
    old, sha, obj, evidence = certify(m, stage, cfg, opt)
    policy = cfg["fusion_policy"]
    file = stage / "mix16.o"
    cfg["mass_limits"] = dict(
        legacy=dict(sha=old, binary="mixPrev16", limit=52),
        wide=dict(sha=sha, binary="mix16", limit=68),
        evidence=evidence,
        paired=bool(opt.mass_pair),
    )
    if opt.mass_pair:
        assert opt.workload and opt.free
        paired_timeout(m, stage, opt.large)
        policy["buffers"]["mixPrev16"] = "prefix"
        prev = stage / "mixPrev16.o"
        assert not prev.exists()
        shutil.copyfile(file, prev)
        assert m.digest(prev) == old
        line = '        binaries["mix16"] = Path("/mid-ab/mix16.o")'
        m.replace_once(
            stage / "c8_live_joint.py",
            line,
            line + '\n        binaries["mixPrev16"] = Path("/mid-ab/mixPrev16.o")',
        )
        line = "    def flagos_select_pv(self, mode):"
        m.replace_once(bench, line, SETTER + "\n" + line)
        m.replace_once(bench, workload.CANDIDATE, CROSS)
    # Only a private, validated copy in the new stage can be changed.
    assert not file.is_symlink() and file.resolve().parent == stage.resolve()
    shutil.copyfile(obj, file)
    assert m.digest(file) == sha
    for key, rec in policy["series"].items():
        i = (16384, 24576, 32768).index(int(key))
        rec["sha"] = sha
        rec["pre_limit_report"] = rec["report"]
        rec["report"] = evidence[i]
        rec["source"] = Path(opt.mass_panels[i]).name
        metadata = m.read(Path(opt.mass_panels[i]) / REPLAY / "report.json")
        rec["build"] = metadata["config"]["variants"]["var1"]["root"]
        if "full_probe" in rec:
            rec["before_limit"] = rec.pop("full_probe")
        rec["rank_l2"] = [
            metadata["ranks"][r]["stats"]["var1"]["l2"] for r in ("0", "1")
        ]
