"""A teacher run can never be exported as natural evaluation or as a timing."""
import hashlib
import json
from pathlib import Path
import shutil


def setup(args, dest):
    src, key = args.teacher
    p = Path(src).resolve() / "results/study.json"
    reqs = json.loads(p.read_bytes())
    cfg = json.loads((dest/"study.json").read_bytes())
    assert len(cfg["arms"]) == 1 and reqs["completed"] and cfg["pages"]
    assert cfg["dataset"] == reqs["config"]["dataset"] and cfg["panel"] == "diagnostic"
    assert not cfg["rotate"] and not cfg["repeat"]
    assert not args.cascade or (args.match and args.detail)
    indices = cfg["indices"]
    assert all(i%4 == j%4 for j,i in enumerate(indices))
    cases = {r["case"]: r for r in reqs["samples"] if r["arm"] == key and r["phase"] == "main"}
    jobs = []
    if args.rotated_trace:
        indices=[indices[j+(k+1)%4] for j in range(0,len(indices),4) for k in range(4)]
    for i in indices:
        row = cases[i]
        assert row["page"] and len(row["ids"]) == 128
        layers = sorted(args.layers) if i in args.detail else []
        info = dict(id=i, full=layers, matched=bool(args.match and layers),
                    save_full=bool(not args.match and layers), portable=cfg["engine"]=="portable",
                    cascade=bool(args.cascade and layers),head_replay=(key=="E" and not args.match),
                    teacher=row["ids"], reference_page=reqs["pages"][str(len(jobs)%4)], request=row["input_hash"])
        assert (row["page"]!=info["reference_page"]) == args.rotated_trace
        if info["matched"]:
            src = args.match.resolve()/"trace-private"/str(i)
            anchor = dest/"teacher-inputs"/str(i)
            anchor.mkdir(parents=True)
            for layer in layers:
                for n in range(1,5):
                    name = f"layer{layer:02d}-block{n}.pt"
                    shutil.copyfile(src/name,anchor/name)
        if args.record_members or args.restore_members:
            assert info["matched"] and key=="B"
            info["members"] = "record" if args.record_members else "restore"
            if args.restore_members:
                ef = args.restore_members.resolve()
                run = json.loads((ef/"results/study.json").read_bytes())
                assert run["completed"] and run["arm"]=="E" and run["device_uuid"]==reqs["device_uuid"]
                sample = next(o for o in run["observations"] if o["case"]==i)
                assert sample["members"]=="record" and sample["request"]==row["input_hash"]
                assert sample["page"]==row["page"]
                for layer in layers:
                    for chunk in (3,4):
                        name = f"ids-{layer:02d}-{chunk}.pt"
                        shutil.copyfile(ef/"trace-private"/str(i)/name,anchor/name)
        jobs.append(info)
    trial = dict(jobs=jobs, source=key, card=reqs["device_uuid"], page_probe=args.page_probe, rotated=args.rotated_trace)
    (dest/"teacher.json").write_text(json.dumps(trial)+"\n")


def collect(cfg, engine, rpc, ask, path, entries, binary, device_uuid, sig):
    from holdout_runner import validate
    from p800_portable_progress import publish
    trial = json.loads(Path("/probe/teacher.json").read_bytes())
    assert device_uuid == trial["card"]
    doc = dict(teacher_forced=True, timing=False, natural=False, source=trial["source"],
               arm=cfg["arms"], observations=[], device_uuid=device_uuid, completed=False,
               page_probe=trial["page_probe"],rotated=trial["rotated"])
    for spec in trial["jobs"]:
        idx = spec["id"]
        item, request = entries[idx]
        assert request == spec["request"]
        if spec["portable"]:
            import pv_features as pv
            key = 29 if cfg["arms"] in ("F", "R", "T", "U") else 24
            pv.POLICY = key
            assert rpc(engine,"switch_policy",key) == [sig[key]]
            if cfg["arms"] in ("C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W"):
                assert rpc(engine, "start_overwrite") == [0]
        assert rpc(engine, "pages_start", True) == [0]
        assert rpc(engine, "trace_start", spec) == [0]
        row = ask(item[1],idx)
        seen, = rpc(engine, "trace_end")
        if spec.get("members"):
            seen["members"] = spec["members"]
        pages, = rpc(engine, "pages_end")
        assert pages == spec["reference_page"]
        ids = validate(row, spec["portable"], binary)
        assert ids == spec["teacher"] and len(ids)==128
        assert seen["teacher_digest"] == hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        if spec["portable"]:
            m, = rpc(engine,"observed_matrix")
            assert m["table"] == sig[key]
            if cfg["arms"] in ("U","Z","n"):
                assert row["sram_norm_calls"]==m["norm_calls"]==380
            seen.update(matrix=m)
            if cfg["arms"] in ("C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W"):
                seen["shadow"], = rpc(engine, "read_overwrite", cfg["arms"])
        doc["observations"].append(dict(case=idx, matched=spec["matched"], layers=spec["full"],
                                        cascade=spec["cascade"],
                                        page=pages, request=request, graph=127, **seen))
        publish(path,doc)
        print("TRACE_OK", cfg["arms"], idx, "matched", spec["matched"], flush=True)
    doc["completed"] = True
    publish(path,doc)
