"""Long-sequence question-level study. The driver inherits the released sampler."""
import hashlib
import json
import time
from pathlib import Path

from holdout_prepare import check, digest, fingerprint
from holdout_runner import DATA, validate
from scoring import grade


def order(group, arms, repeat, rotate, all_pages=False):
    """Four 257-page requests bring the allocator back to the same position."""
    assert len(arms) in (1, 2)
    first = [(j, int((group + j) % 4 in (1, 2)) % len(arms)) for j in range(4)]
    assert not all_pages or rotate
    for phase, shift, turns in (("main", 0, range(len(arms))),
                                ("repeat", 0, reversed(range(len(arms))) if repeat else ()),
                                ("rotate", 1, range(len(arms)) if rotate else ()),
                                ("rot2", 2, reversed(range(len(arms))) if all_pages else ()),
                                ("rot3", 3, range(len(arms)) if all_pages else ())):
        for turn in turns:
            for slot, choice in first:
                j = (slot + shift) % 4
                yield phase, j, arms[(choice + turn) % len(arms)]


def evaluate(engine, args, rpc, report, warmup, ask):
    from transformers import AutoTokenizer
    from p800_portable_progress import publish
    from study_worker import config, stamp

    if not __debug__:
        raise RuntimeError("Run with assertions")
    cfg = config()
    portable = args.arm == "portable"
    assert cfg["engine"] == args.arm
    if cfg["panel"] == "diagnostic":
        manifest = check(DATA)
    else:
        from unseen import validate_unseen
        manifest = validate_unseen(DATA)
    assert digest(DATA / "manifest.json") == cfg["dataset"]
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    builds = json.loads(Path("/probe/k640-build.json").read_bytes()) if portable else {}
    assert report["effective_graph_mode"] == "FULL_DECODE_ONLY" and report["device_uuid"]
    result = dict(config=cfg, device_uuid=report["device_uuid"], graph=report["effective_graph_mode"],
                  vllm=report["vllm"], signatures={}, completed=False, samples=[],
                  binaries={k: builds[k] for k in ("binary", "early", "sampler")} if portable else {})
    result["native"] = report.get("native_dispatch")
    if cfg["arms"] in ("X", "Y", "H", "O", "J", "K", "h", "k"):
        result["vendor_factor"] = json.loads(Path("/probe/results/vendor_factor.json").read_bytes())
    engine._p800_natural_sampling = True
    assert rpc(engine, "set_p800_natural_sampling", True) == [0]
    for i in range(-4, 0):
        row = ask(warmup, i if portable else i + 4)
        assert row["audit"]["natural_sampling"] and len(row.pop("natural_token_ids")) == 128
        report["warmup"].append({"wall_s": row["wall_s"]})
    if portable:
        import pv_features as pv
        sig, = rpc(engine, "register_matrix")
        assert sig == {k: stamp(pv.budget_matrix(k)) for k in (24, 29)}
        assert sig[24] != sig[29]
        result["signatures"] = sig
    if cfg.get("preheat"):
        private = Path("/probe/preheat.json")
        assert digest(private) == cfg["preheat"]
        result["preheat"] = []
        for j, prompt in enumerate(json.loads(private.read_bytes())):
            arm = cfg["arms"][(j + j // 4) % len(cfg["arms"])]
            if portable:
                key = 29 if arm in ("F", "r", "T", "U") else 24
                pv.POLICY = key
                assert rpc(engine, "switch_policy", key) == [sig[key]]
            overwrite = arm in ("C", "M", "N", "m", "n", "P", "V", "Q", "G", "I", "L", "S", "W", "D")
            if overwrite:
                assert rpc(engine, "start_overwrite") == [0]
            assert rpc(engine, "pages_start", cfg["pages"]) == [0]
            warm = ask(prompt, j)
            rpc(engine, "pages_end")
            validate(warm, portable, builds.get("binary"))
            if portable:
                assert rpc(engine, "observed_matrix")[0]["table"] == sig[key]
            if overwrite:
                rpc(engine, "read_overwrite", arm)
            result["preheat"].append([arm, warm["wall_s"]])
        assert len(result["preheat"]) == 8
    entries = {}
    with (DATA / "questions.jsonl").open(encoding="utf-8") as stream:
        for j, (case, line) in enumerate(zip(manifest["cases"], stream, strict=True)):
            if j in cfg["indices"]:
                item = json.loads(line)
                domain, _, request = case
                assert item[0] == domain and fingerprint(item[1]) == request
                entries[j] = item, request
    if Path("/probe/teacher.json").is_file():
        from teacher import collect
        return collect(cfg, engine, rpc, ask, args.output, entries, builds.get("binary"),
                       report["device_uuid"], result["signatures"])
    start = time.monotonic()
    signatures = {}
    all_ids = cfg["indices"]
    rows = result["samples"]
    for g in range(len(all_ids) // 4):
        batch = all_ids[4*g:4*g+4]
        for phase, j, arm in order(g, cfg["arms"], g < cfg["repeat"], g < cfg["rotate"], cfg.get("all_pages") and g < cfg["rotate"]):
            i = batch[j]
            item, request = entries[i]
            if portable:
                key = 29 if arm in ("F", "r", "T", "U") else 24
                pv.POLICY = key
                assert rpc(engine, "switch_policy", key) == [sig[key]]
            if arm in ("C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W"):
                assert rpc(engine, "start_overwrite") == [0]
            assert rpc(engine, "pages_start", cfg["pages"]) == [0]
            row = ask(item[1], i)
            pages, = rpc(engine, "pages_end")
            if cfg["pages"]:
                slot = len(rows) % 4
                assert pages == signatures.setdefault(slot, pages), (i, slot, arm)
                assert len(signatures) == len(set(signatures.values()))
            ids = validate(row, portable, builds.get("binary"))
            marks = grade(tok, item, ids)
            sample = dict(case=i, arm=arm, phase=phase, slot=len(rows) % 4, page=pages,
                          domain=item[0], input_hash=request, score=marks, ids=ids, token_sha=stamp(ids),
                          graph_replays=row["audit"]["graph_replays"],
                          **{k: row[k] for k in ("prefill_s", "decode_s", "wall_s")})
            if portable:
                observation, = rpc(engine, "observed_matrix")
                assert observation["table"] == sig[key]
                assert all(d["policy"] == key and stamp(d["per_layer"]) == sig[key]
                           for d in row["pv_dispatch"].values())
                if arm in ("U","Z","n"):
                    assert row["sram_norm_calls"]==observation["norm_calls"]==380
                sample.update(region=observation, repaired=row["repair_merges"],
                              targeted=row["repair_targeted"],
                              qk=row["audit"]["portable_prefill_dispatch"]["prefill_native_int8_qk"],
                              long=[row["long_mixed_launches"][k] for k in (24576,32768)],
                              early=[row["early_kv_launches"][k] for k in (8192,16384)])
            if arm in ("C", "M", "N", "m", "n", "P", "D", "V", "Q", "G", "I", "L", "S", "W"):
                sample["shadow"], = rpc(engine, "read_overwrite", arm)
            rows.append(sample)
            if len(rows) == 1 or len(rows) % 16 == 0:
                publish(args.output, result)
                print("PROG", len(rows), "requests", round(time.monotonic()-start, 1), "s", flush=True)
    assert sum(v["phase"] == "main" for v in rows) == len(entries) * len(cfg["arms"])
    result.update(pages=signatures, completed=True)
    publish(args.output, result)
