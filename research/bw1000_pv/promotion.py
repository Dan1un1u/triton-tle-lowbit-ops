"""One locked S296 admission against the exact older S241 compute tree.

Use the evaluation utilities at bb1be271 or later. Never mount prompts during
the numerical checks. Only the reduced rows and audit receipts leave the host.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import tempfile

import next_check
from next_stage import comparison, extract, validate
from panel_report import bridge_receipt, export, identity, publish, read
from qualification import alternate_receipt
from unseen import SEAL, SEAL2, verify

REVS = {"s296": "bb1be271d6321ded5dea8f1c070b77fc6a4bc05d",
        "s241": "652887c44721f42bae6c3a1a6519ffb09a879b01"}
# Only the seal and protocol change in the temporary S241 evaluation copy.
BEFORE = "e75fab16900712df971287bb4dae62e012c7e82aec0a4538085618bf81535bd8"
AFTER = "4fa21876f436fbc3990d1f01eb774f97b0a6dbb52209e88368582a36e65684c8"
MAP = "e1dd7b29af3954767b18752bee6cff9e48b8169d1fcc49983c94457b59975b6e"
EDITS = {"hidden_qkv", "norm_router", "wave_tail"}
ORDER = ("bf16", "native", "frozen", "v1119", "s241", "s296")
SUB = {"s241": "candidate", "s296": "bridge-natural"}
LABEL = {"s241": "s241fixed", "s296": "s296bridge"}


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, data):
    with p.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


def sources(root):
    """Compare worktrees against raw blobs, including files with CRLF clean filters."""
    from checkout_receipt import check
    adapter = read(root/"panel-adapter.json")
    assert adapter == {"before": BEFORE, "after": AFTER}
    records = {}
    for name, rev in REVS.items():
        tree = root/name.replace("s", "src", 1)
        receipt = read(root/("receipt"+name[1:]+".json"))
        assert receipt["verified"] and receipt["source"] == rev and receipt["extra_files"] == 0
        if name == "s296":
            assert check(tree, rev) == receipt
        else:
            # No writes to the tested checkout. Reconstruct the aggregate of
            # the clean tree in memory, substituting the original two constants.
            path = "research/bw1000_pv/unseen.py"
            assert sha(tree/path) == AFTER
            data = (tree/path).read_bytes().replace(SEAL2.encode(), SEAL.encode()).replace(
                b"bw-followup-distinct-v2", b"bw-followup-distinct-v1")
            assert hashlib.sha256(data).hexdigest() == BEFORE
            assert subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree).decode().strip() == rev
            h = hashlib.sha256()
            files = set()
            entries = subprocess.check_output(["git", "ls-tree", "-rz", rev], cwd=tree)
            for line in entries.rstrip(b"\0").split(b"\0"):
                fields, raw = line.split(b"\t", 1)
                item = raw.decode()
                target = tree/item
                assert target.is_file() and not target.is_symlink()
                files.add(item)
                src = data if item == path else target.read_bytes()
                h.update(fields.split()[0]+b"\0"+raw+b"\0"+hashlib.sha256(src).digest())
            assert h.hexdigest() == receipt["raw_sha256"]
            assert {p.relative_to(tree).as_posix() for p in tree.rglob("*") if p.is_file()} == files | {".git"}
        records[name] = receipt
    return dict(checkouts=records, adapter=adapter)


def recipe(cfg, name):
    assert cfg["variant"] == 1153 and cfg["dataflow"] == "1153/256/pack4_kn"
    assert cfg["refinement"]["sha256"] == MAP
    assert cfg["refinement"]["counts"] == {"1153":32,"1184":6,"1213":8,"1215":6,"1246":140}
    assert cfg["decode_pages"]["choice"] == "flip8" and cfg["decode_mv"]["modes"] == {"gate":87}
    assert cfg["producer"]["method"] == {"s296":"dpp16","s241":"q32_vec2_rcp"}[name]
    assert "direct_mode" not in cfg["producer"]["out_rows"]
    assert not {"mix_norm","mix_reference"}.intersection(cfg)
    assert EDITS.intersection(cfg) == (EDITS if name == "s296" else set())
    if name == "s296":
        assert cfg["wave_tail"]["mode"] == 31 and cfg["wave_tail"]["calls"] == 48
        assert cfg["hidden_qkv"]["mode"] == [16,True,256]
        assert not any(cfg[k]["shadow"] for k in EDITS)


def metrics(op, tests):
    assert op["verified"]
    row, = (r for r in op["tests"] if (r["layer"],r["keys"],r["dtype"]) == (47,32768,"fp16"))
    t = row["time"]
    assert t["graph_replay_verified"] and t["variants"]["1246"]["full_matches_ready"]
    times = {}
    for kind in ("full","ready"):
        m = t["median_us"]
        vals = {k:m[k+"_"+kind]/1000 for k in ("vendor","frozen","pv1119","pv1246")}
        assert all(math.isfinite(x) and x > 0 for x in vals.values())
        times[kind] = {**vals, "speed": vals["vendor"]/vals["pv1246"]}
    assert len(tests) == 192 and {(r["layer"],r["keys"]) for r in tests} == {
        (i,n*8192) for i in range(48) for n in range(1,5)}
    info = {}
    for metric,head in [("same_l2","head_same_l2"),("pv_only_l2","head_pv_l2"),
                        ("actual_l2","head_actual_l2")]:
        assert all(len(r[head]) == 32 and r["elements"] == 8192*32*128 for r in tests)
        for k,vals in [(metric, [(r[metric],r["layer"],r["keys"]) for r in tests]),
                       (head, [(v,r["layer"],r["keys"],i) for r in tests for i,v in enumerate(r[head])])]:
            assert all(math.isfinite(z[0]) and z[0]>=0 for z in vals)
            worst = max(vals)
            info[k] = dict(n=len(vals), maximum=worst[0], where=list(worst[1:]),
                           median=statistics.median(z[0] for z in vals), over=sum(z[0]>=.01 for z in vals))
    return dict(ms=times, op_same=row["accuracy"]["1246"]["same_l2"], error=info)


def hardware(dest):
    records = {}
    for name, label in LABEL.items():
        sub = dest/name
        for folder in sorted(sub.iterdir()):
            next_check.check(folder)
        d = sub/label
        m = read(d/"manifest.json")
        assert m["source"] == REVS[name]
        fixed = read(d/"solo.json")
        op = read(d/"both.json")
        assert op["binary"] == fixed["binary"] == read(d/"linked.json")["binary"]
        audit = fixed["samples"][0]["audit"]
        recipe({**fixed,**audit}, name)
        n = read(d/"spans.json")["nodes"]
        assert n == {"s241":579,"s296":436}[name]
        records[name] = dict(board=m["board"], source=m["source"], binary=fixed["binary"], nodes=n,
                             pages=fixed["page_proof"]["library"], mv=fixed["mv_proof"]["library"],
                             plan=fixed["refinement"]["sha256"])
    assert records["s296"]["board"] == records["s241"]["board"]
    live = read(dest/"s296/s296live/checked.json")
    assert live["verified"] and live["complete"] and live["binary"] == records["s296"]["binary"]
    return dict(hardware=records, **metrics(read(dest/"s296/s296/both.json"),live["tests"]))


def preflight(root, dest):
    record = sources(root)
    with tempfile.TemporaryDirectory(dir=dest.parent) as temp:
        stage = Path(temp)
        export(root/"s296", stage/"s296", "s296", ("activity","bridge","live"))
        export(root/"s241", stage/"s241", "s241", ("activity",))
        result = hardware(stage)
        save(stage/"preflight.json", {**record, **result})
        if dest.exists():
            raise FileExistsError(dest)
        dest.mkdir()
        for f in list(stage.iterdir()):
            f.rename(dest/f.name)
    print(json.dumps(result, indent=2))


def numerical_ok(pre):
    return (pre["ms"]["full"]["speed"] >= 1.2 and 0 <= pre["op_same"] < .01 and
            all(0 <= pre["error"][k]["maximum"] < .01
                for k in ("same_l2", "head_same_l2", "pv_only_l2", "head_pv_l2")))


def collect(root, dest, panel, first, cases):
    pre = read(dest/"preflight.json")
    assert all(pre[k] == v for k,v in sources(root).items())
    assert all(pre[k] == v for k,v in hardware(dest).items()) and numerical_ok(pre)
    prior = verify(first)
    reserved = verify(panel)
    assert sha(first/"panel.json") == SEAL and sha(panel/"panel.json") == SEAL2
    from runner import check_cases
    check_cases(cases, True, True)
    original = read(cases/"source.json")
    assert set(reserved["inputs"]).isdisjoint(set(original["inputs"]) | set(prior["inputs"]))
    assert set(reserved["identities"]).isdisjoint(prior["identities"])
    data = dict(alternates=alternate_receipt(panel/"panel.json"))
    records = {}
    for name in ORDER:
        key = "s241" if name == "s241" else "s296"
        base = root/key
        stage = base/"holdout"/SUB.get(name,name)
        board, rev = identity(stage)
        assert board == pre["hardware"][key]["board"] and rev == REVS[key]
        result = extract(stage/"requests.json")
        cfg = result["config"]
        assert cfg["case_set"] == SEAL2 and len(result["rows"]) == 384
        assert {r["request"]:r["domain"] for r in result["rows"]} == reserved["inputs"]
        assert cfg["bus"] == int(board.split(":")[1],16)
        if name in SUB or name=="v1119":
            assert cfg["binary"] == pre["hardware"][key]["binary"]
            assert sha(stage/"proof.json") == sha(base/"op/op.json")
        if name in SUB:
            recipe(cfg,name)
            shadow = base/("bridge-shadow" if name=="s296" else "mvshadow")
            if name=="s296":
                assert bridge_receipt(base,stage,shadow,(board,rev),{},cfg)=={"hidden","router","tail"}
            for a,b in [("route-proof.json",base/"route/route-audit.json"),
                        ("moe-proof.json",base/"moe/moe.json"),
                        ("page-checked.json",shadow/"page-audit.json"),
                        ("mv-checked.json",shadow/"mv-audit.json")]:
                assert sha(stage/a)==sha(b)
            data[name+"_joint"] = stage/"joint.json"
        records[name] = result
    check_arms(dest,pre,records)
    data.update(records)
    publish(dest/"panel",root/"s296/holdout/bridge-natural",data,
            series=2, reference=REVS["s241"], seal=SEAL2, order=list(reversed(ORDER)))


def check_arms(dest, pre, arms):
    index = None
    for name in ORDER:
        record = arms[name]
        validate(record)
        cfg = record["config"]
        assert cfg["case_set"]==SEAL2 and len(record["rows"])==384
        assert cfg["arm"] == ("pv" if name in ("s241","s296","v1119") else name)
        assert cfg["bus"] == int(pre["hardware"]["s296"]["board"].split(":")[1],16)
        seq = [(r["request"],r["domain"],r["shard"],r["index"]) for r in record["rows"]]
        if index is None:
            index = seq
        assert seq == index
        if name=="v1119":
            assert cfg["variant"]==1119 and not cfg.get("refinement") and not cfg.get("dataflow")
            assert cfg["binary"] == pre["hardware"]["s296"]["binary"]
        if name not in SUB:
            continue
        recipe(cfg,name)
        fixed = read(dest/name/LABEL[name]/"solo.json")
        a = fixed["samples"][0]["audit"]
        for k in ("binary","stage","dataflow","policy","refinement"):
            assert cfg[k] == fixed[k]
        for k in ("decode_mv","decode_pages","producer",*sorted(EDITS)):
            assert cfg.get(k) == a.get(k), (name,k)
        assert cfg["producer_sha"] == sha(dest/name/LABEL[name]/"joint.json")


def shard_effects(arms):
    def one(s, omit):
        def mean(key, field):
            return statistics.fmean(x[field] for x in arms[key]["rows"] if (x["shard"]==s) != omit)
        t = mean("s296","wall_s")
        return dict(shard=s, ratio=mean("bf16","wall_s")/t, saved_ms=(mean("s241","wall_s")-t)*1000,
                    vs_native=mean("s296","correct")-mean("native","correct"),
                    vs_s241=mean("s296","correct")-mean("s241","correct"))
    return {name:[one(i,omit) for i in range(6)]
            for name,omit in (("each",False),("leave_out",True))}


def decision(pre, full, slices):
    assert full["n"] == 384 and full["draws"]==20000 and full["seed"]==261226
    pairs = full["pairs"]
    a = pairs["s296_vs_s241"]
    native = pairs["s296_vs_native"]["tasks"]["all"]
    old = a["tasks"]["all"]
    assert [r["shard"] for r in slices["each"]] == list(range(6))
    gates = dict(numerical=numerical_ok(pre),
                 speed=pairs["s296_vs_bf16"]["speed"]["wall_s"]["ratio"]>=1.90,
                 paired=a["speed"]["wall_s"]["saved_ci95_ms"][0]>0,
                 all_shards=all(r["saved_ms"]>0 for r in slices["each"]),
                 vs_s241=old["delta"]>=-.01 and old["ci95"][1]>=0,
                 vs_native=native["delta"]>=-.03 and native["ci95"][1]>=0)
    return {"gates":gates,"selected":"S296" if all(gates.values()) else "S241"}


def score(dest):
    pre = read(dest/"preflight.json")
    assert pre["adapter"] == dict(before=BEFORE,after=AFTER)
    assert all(pre[k]==v for k,v in hardware(dest).items())
    folder = dest/"panel"
    m = read(folder/"manifest.json")
    assert m["source"]==REVS["s296"] and m["board"]==pre["hardware"]["s296"]["board"]
    assert m["notes"] == dict(series=2,reference=REVS["s241"],seal=SEAL2,order=list(reversed(ORDER)))
    names = set(ORDER) | {"s241_joint", "s296_joint","alternates"}
    assert set(m["files"]) == {k+".json" for k in names}
    for k,v in m["files"].items():
        assert sha(folder/k)==v
    arms = {k:read(folder/(k+".json")) for k in ORDER}
    check_arms(dest,pre,arms)
    for key in SUB:
        assert sha(folder/(key+"_joint.json")) == arms[key]["config"]["producer_sha"]
    alt = read(folder/"alternates.json")
    assert alt["seal"]==SEAL2
    full = comparison(arms)
    cut = comparison(arms,exclude_alternates=alt["excluded"])
    assert cut["n"] == 372
    slices = shard_effects(arms)
    return dict(full=full,sensitivity=cut,shards=slices,**decision(pre,full,slices))


def tables(dest, result):
    """Render the locked whole panel and the prescribed supporting checks."""
    from next_tables import LABELS, describe, detail, live_rows, table

    yield "# BW1000 第二套独立 384 题验收"
    yield ""
    yield f"按[运行前规则](S296_PROMOTION.md)选择 **{result['selected']}**。"
    yield "S296 始终使用常规 O 编码。两版分别重编，单卡单并发，32K 输入、8K 分块、128 自然生成输出，每次请求重放 127 次 Decode 图。"
    yield ""
    yield "## 整模"
    yield ""
    yield from describe(result["full"], LABELS, "s296")
    yield "## 稳定性与敏感性"
    yield ""
    rows = []
    for a,b in zip(result["shards"]["each"],result["shards"]["leave_out"],strict=True):
        rows.append([a["shard"]+1, f'{a["ratio"]:.4f}×', f'{a["saved_ms"]:+.2f}',
                     f'{b["ratio"]:.4f}×', f'{b["saved_ms"]:+.2f}', f'{100*b["vs_native"]:+.2f}'])
    yield from table(["分片","该片对 BF16","该片比 S241 省 ms","去该片对 BF16",
                      "去该片比 S241 省 ms","去该片相对原生 W8A8 得分差 pp"], rows)
    yield "排除 12 道使用历史支持段落的 SQuAD 题后，剩余 372 题只用于敏感性复核。"
    yield ""
    rows = []
    for group in ("full","sensitivity"):
        s = result[group]
        rows.append([s["n"], *(s["arms"][k]["tasks"]["all"]["hits"] for k in ("native","s241","s296")),
                     f'{100*s["pairs"]["s296_vs_native"]["tasks"]["all"]["delta"]:+.2f}',
                     f'{s["pairs"]["s296_vs_bf16"]["speed"]["wall_s"]["ratio"]:.4f}×'])
    yield from table(["题数","原生 W8A8 答对","S241 答对","S296 答对","S296 对原生得分差 pp","S296 对 BF16"], rows)
    yield "## S296 单算子和真实轨迹"
    yield ""
    yield from detail(dest/"s296/s296")
    yield ""
    yield "下表使用单条真实激活轨迹，不能推断全部自然请求的误差上限。"
    yield ""
    tests = read(dest/"s296/s296live/checked.json")["tests"]
    yield from table(["误差","粒度","样本","中位","最差","层/总 KV/头","≥1%"], live_rows(tests))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p=argparse.ArgumentParser()
    p.add_argument("action",choices=["preflight","collect","score","check","tables"])
    p.add_argument("dest",type=Path)
    for flag in ("root","panel","first","cases"):
        p.add_argument("--"+flag,type=Path)
    a=p.parse_args()
    if a.action=="preflight":
        preflight(a.root.resolve(), a.dest.resolve())
        if not numerical_ok(read(a.dest/"preflight.json")):
            raise SystemExit("Rejected before inference")
    elif a.action=="collect":
        collect(a.root.resolve(),a.dest.resolve(),a.panel,a.first,a.cases)
    else:
        path=a.dest/"result.json"
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            result=score(a.dest)
        if a.action=="score":
            save(path,result)
        else:
            assert result==read(path)
        if a.action=="tables":
            import sys
            sys.stdout.reconfigure(encoding="utf-8", newline="\n")
            print("\n".join(tables(a.dest,result)).rstrip())
        else:
            print(result["selected"], result["gates"])
