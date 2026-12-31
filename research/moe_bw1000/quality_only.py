"""Score 16 development cases on spare BW1000s, one model per board.

Only frozen official controls are eligible. This produces neither a timing
receipt nor an independent panel. Device-bound candidate proofs stay local
to their original board. No request text or token arrays enter the summary.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from quality_slice import select

PV = Path(__file__).resolve().parents[1] / "bw1000_pv"
sys.path.insert(0, str(PV))
import checkout_receipt
from unseen import PRIMARY

REFERENCE = "bb1be271d6321ded5dea8f1c070b77fc6a4bc05d"
DOMAINS = dict(hotpot=192, squad=96, lookup=96)
SHARDS = list(range(6))
SMALL = dict(hotpot=6, squad=6, lookup=4)


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def distribution(idle, allowed, cap):
    """Use at most three boards. Reserve two even if all are idle."""
    assert 1 <= cap <= 3
    available = sorted(set(idle))
    eligible = [v for v in available if v in allowed]
    n = min(len(eligible), cap, len(available) - 2)
    if n < 1:
        raise RuntimeError("No eligible spare board after reserving two")
    return {d: SHARDS[i::n] for i, d in enumerate(eligible[:n])}


def idle_devices():
    for device in sorted(Path("/dev/dri").glob("renderD[0-9]*")):
        root = Path("/sys/class/drm") / device.name / "device"
        if ((root / "vendor").read_text().strip(), (root / "device").read_text().strip()) != (
                "0x1d94", "0x6320"):
            continue
        cards = list((root / "drm").glob("card[0-9]*"))
        if len(cards) != 1 or int((root / "gpu_busy_percent").read_text()):
            continue
        if int((root / "mem_info_vram_used").read_text()) >= 64 * 2**20:
            continue
        card = device.parent / cards[0].name
        if not (device.is_char_device() and card.is_char_device()):
            continue
        rc = subprocess.run(["fuser", "-s", device, card]).returncode
        if rc == 1:
            yield device


def checked(raw, shards, expected=None):
    assert raw["complete"] and raw["natural"] and raw["shards"] == shards
    assert shards and len(set(shards)) == len(shards) and set(shards) <= set(SHARDS)
    assert raw["case_set"] == PRIMARY and not raw.get("independent")
    assert raw["arm"] in ("bf16", "native") and raw["graph_mode"] == "FULL_DECODE_ONLY"
    assert (raw["input_tokens"], raw["output_tokens"], raw["chunk"]) == (32768, 128, 8192)
    o, d = raw["options"], raw["dispatch"]
    assert o["max_num_seqs"] == o["tensor_parallel_size"] == d["visible_devices"] == 1
    assert not o["enable_prefix_caching"] and not o["enforce_eager"] and o["enable_chunked_prefill"]
    assert o["max_num_batched_tokens"] == 8192 and o["max_model_len"] == 32896
    assert d["device"] == "BW" and d["rank"] == 0
    assert raw["sampling"] == dict(temperature=0., min_tokens=0, max_tokens=128, ignore_eos=True)
    if raw["arm"] == "native":
        assert o["quantization"] == "slimquant_marlin"
        assert d["schemes"]["CompressedTensorsW8A8Int8"] == 96
        assert d["quant_methods"]["CompressedTensorsW8A8Int8MarlinMoEMethod"] == 48
    else:
        assert o["moe_backend"] == "aiter" and raw["aiter_graph"] == {"1:10005+20000":48}
        assert raw["solution"] == {"1":"10005+20000","8192":"13001+23001"} and raw["aiter_prefill"] == 192
    records = {}
    for row in raw["samples"]:
        key = row["shard"], row["index"]
        assert key not in records and row["domain"] in DOMAINS
        a = row["audit"]
        assert a["rank"] == 0 and a["graph_replays"] == 127 and a["frozen_output_steps"] == 0
        assert a["scheduled_items"] == [8192] * 4 + [1] * 127 + [0]
        score = row["score"]
        assert isinstance(score["correct"], bool) and 0 <= score["response_tokens"] <= 128
        if row["domain"] == "lookup":
            assert set(score) == {"correct","response_tokens","fields"}
            assert 0.0 <= score["fields"] <= 1.0
        else:
            assert set(score) == {"correct","response_tokens","token_f1","answer_sha"}
            assert 0.0 <= score["token_f1"] <= 1.0
            assert re.fullmatch(r"[0-9a-f]{64}", score["answer_sha"])
        for h in (row["output_hash"], row["input_hash"]):
            assert re.fullmatch(r"[0-9a-f]{64}", h)
        records[key] = row
    if expected is None:
        expected = {(s,i) for s in shards for i in range(64)}
    assert set(records) == set(expected)
    return records


def development(original):
    """Join by question, never by row position. Only use the old 16 dev inputs."""
    assert original["shards"] in ([0], SHARDS) and original["case_set"]==PRIMARY
    assert len(original["samples"]) in (16,384)
    rows=[r for r in original["samples"] if r["shard"]==0 and 0<=r["index"]<16]
    ref=checked(dict(original,shards=[0],samples=rows),[0],{(0,i) for i in range(16)})
    assert Counter(r["domain"] for r in rows)==SMALL
    order=sorted(ref)
    head=[next(i for i in order if ref[i]["domain"]==domain) for domain in SMALL]
    return {i:ref[i] for i in head+[i for i in order if i not in head]}


def merge(original, parts, *, small=True):
    ref = development(original) if small else checked(original, SHARDS)
    domains=SMALL if small else DOMAINS
    assert len({v["input_hash"] for v in ref.values()}) == sum(domains.values())
    assert 1 <= len(parts) <= (2 if small else 3)
    combined, seen = {}, set()
    boards = []
    for slot,(raw, shards) in enumerate(parts):
        for name in ("arm","case_set","sampling","pages","options"):
            assert raw[name] == original[name]
        assert raw["dispatch"] == dict(original["dispatch"],pci_bus_id=raw["dispatch"]["pci_bus_id"])
        bus = raw["dispatch"]["pci_bus_id"]
        assert bus not in seen
        seen.add(bus)
        if small:
            assert shards==[0]
            cases=[(s,i,(row["domain"],)) for (s,i),row in ref.items()]
            expected=[(s,i) for s,i,_ in select(cases,slot,len(parts))]
            group=checked(raw,[0],expected)
            assert list(group)==expected
        else:
            group = checked(raw, shards)
        assert not (group.keys() & combined.keys())
        combined.update(group)
        boards.append(dict(slot=slot,shards=shards, count=len(group)))
    assert ref.keys() == combined.keys()
    assert Counter(v["domain"] for v in combined.values()) == domains
    scores = {}
    for name in domains:
        rows = [(ref[k],b) for k,b in combined.items() if b["domain"] == name]
        assert all((a["input_hash"],a["domain"]) == (b["input_hash"],b["domain"]) for a,b in rows)
        def hits(i):
            return sum(pair[i]["score"]["correct"] for pair in rows)
        scores[name] = dict(n=len(rows), reference_hits=hits(0), pooled_hits=hits(1),
                            output_changed=sum(a["output_hash"] != b["output_hash"] for a,b in rows),
                            score_changed=sum(a["score"] != b["score"] for a,b in rows))
    return dict(quality_only=True, timing_eligible=False, independent=False, case_set=PRIMARY,
                split="development16" if small else "regression384",
                arm=original["arm"], prompts=len(combined), graph_replays_per_prompt=127,
                boards=boards, scores=scores)


def collect(folder):
    raw = read(folder/"requests.json")
    pci, render, _ = (folder / "device.txt").read_text().split()
    assert int(pci.split(":")[1],16) == raw["dispatch"]["pci_bus_id"]
    src = read(folder / "run.json")["source"]
    for name in ("pv_common.py", "pv_official.py"):
        assert sha(folder/name) == src[name]
    return raw, render, (folder/"image.txt").read_text().strip(), src


def run(a):
    assert __debug__ and a.cards in (1, 2, 3)
    original, _, image, codes = collect(a.reference)
    small = not a.full_regression
    if small:
        development(original)
    else:
        checked(original, SHARDS)
    assert not a.out.exists()
    src = a.ref_src.resolve()
    checkout_receipt.check(src, REFERENCE)
    runner = src / "research/bw1000_pv/runner.py"
    for name, digest in codes.items():
        assert Path(name).name == name and sha(runner.parent / name) == digest
    idle = set(idle_devices())
    plan = distribution(idle, set(a.devices) if a.devices else idle, min(a.cards,2) if small else a.cards)
    tasks = [(d,[0] if small else shards,i) for i,(d,shards) in enumerate(plan.items())]
    print({str(d): (16//len(tasks) if small else len(shards)*64) for d,shards,_ in tasks}, flush=True)
    if a.preview:
        return
    assert not any(r.resolve() in a.out.resolve().parents for r in (src,PV.parents[1],a.cases,a.reference))
    a.out.mkdir(mode=0o700, parents=True)
    begin = time.monotonic()

    def child(pair):
        d, shards, slot = pair
        dest = a.out / ("worker-" + str(slot))
        if small:
            command = [sys.executable, "-B", Path(__file__).with_name("quality_slice.py"),
                       "--gpu",d,"--out",dest,"--cases",a.cases,"--arm",original["arm"],
                       "--ref-src",src,"--slot", str(slot),"--count",str(len(tasks))]
        else:
            command = [sys.executable, "-B", runner, "--gpu", d, "--out", dest,
                       "--inputs", a.cases, original["arm"], "--natural", "--shards", *map(str,shards)]
        with dest.with_suffix(".log").open("xb") as stream:
            subprocess.run(command, check=True, stdout=stream, stderr=subprocess.STDOUT)
        part, device, worker_image, source = collect(dest)
        assert device == str(d) and worker_image == image and source == codes
        if small:
            assert sha(dest/"quality_slice.py")==sha(Path(__file__).with_name("quality_slice.py"))
        else:
            assert (dest/"commit.txt").read_text().strip() == REFERENCE
        return part, shards, sha(dest/"requests.json")

    with ThreadPoolExecutor(max_workers=len(plan)) as pool:
        jobs = list(pool.map(child, tasks))
    report = merge(original, [(data, group) for data, group, _ in jobs], small=small)
    if small:
        report["selector"]=sha(Path(__file__).with_name("quality_slice.py"))
    report.update(reference=REFERENCE, image=image, frozen_digest=sha(a.reference/"requests.json"),
                  receipts=[digest for _, _, digest in jobs], idle_before=len(idle),
                  batch_elapsed_s=round(time.monotonic()-begin,2))
    with (a.out / "quality.json").open("x") as stream:
        json.dump(report, stream, sort_keys=True, indent=2, allow_nan=False)
    print(report["scores"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to audit the panel")
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    for key in ("cases", "out", "ref-src"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--reference","--full",type=Path,required=True,
                   help="Corresponding 16-prompt control or a completed historical control")
    p.add_argument("--full-regression",action="store_true",
                   help="Explicit original-panel regression only. This never unlocks a holdout.")
    p.add_argument("--devices", nargs="+", type=Path, help="Restrict to specific idle render nodes")
    p.add_argument("--cards", type=int, choices=(1,2,3), default=1,
                   help="One by default. Request two to check a sharded screen or up to three for full regression.")
    p.add_argument("--preview", action="store_true")
    run(p.parse_args())
