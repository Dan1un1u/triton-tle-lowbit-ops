"""Audit live and frozen numerical probes, without copying activations or timings."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from receipt import origin, read, sha
from risk import first_layers

PROBES = {
    "base": "e73d5c2e0b7ef8ce5af3ddeaae40903b87e330b164ff029cfe2c35493d909432",
    "squad96": "37e927c9bbd311cca765d5980a543a4851ff834bfb0a03b65df6ceda93e444d6",
    "lookup277": "de892352beb39272d51409b208a3c4f30c5696056d1f30613e744a8a715cabcb",
}


def q_digest(p):
    # Hash just the contiguous BF16 storage of one probe. Exclude the zip
    # directory, timestamp, file identity, and PyTorch serializer metadata.
    with ZipFile(p) as z:
        (item,) = [x for x in z.infolist() if x.filename.endswith("/data/0")]
        assert item.file_size == 8192 * 32 * 128 * 2
        with z.open(item) as src:
            h = hashlib.sha256()
            for data in iter(lambda: src.read(2**20), b""):
                h.update(data)
    return h.hexdigest()


def inspect(folder, name, live, all_chunks=False):
    meta = read(folder / "inputs.json")
    assert meta["complete"] and meta["counts"] == {"kv": 192, "q": 192}
    assert meta["chunk"] == 8192 and meta["graph_mode"] == "FULL_DECODE_ONLY"
    assert meta["input_tokens"] == 32768 and meta["output_tokens"] == 128
    assert meta["dispatch"]["visible_devices"] == 1
    # The very first frozen base dump has no prompt digest. Mark this
    # explicitly and compare the first Q in addition to checking the run.
    assert (name == "base" and not live and "input_hash" not in meta) or meta["input_hash"] == PROBES[name]
    a = meta["diagnostic_only"]["audit"]
    assert a["graph_replays"] == 127 and a["frozen_output_steps"] == 128
    assert [v for v in a["scheduled_items"] if v > 1] == [8192] * 4
    assert a["attention_kv_lengths"] == {str(i * 8192): 48 for i in range(1, 5)}
    if live:
        row = a["pv"]
        assert row["variant"] == meta["variant"]
        expected = {str(i * 8192): 48 for i in range(2, 5)}
        if all_chunks:
            expected["8192"] = len(first_layers(row["variant"]))
        assert bool(meta.get("all_chunks")) == all_chunks
        assert row["calls"] == sum(expected.values()) and row["by_keys"] == expected
    else:
        assert not a.get("pv") and "variant" not in meta
    for stem, count in (("kv", 192), ("q", 192 if all_chunks else 144)):
        assert len(list(folder.glob(stem + "-*.pt"))) == count
    return dict(
        digest=sha(folder / "inputs.json"),
        input_hash=meta.get("input_hash"),
        bus=meta["dispatch"]["pci_bus_id"],
        q_16k_l0=q_digest(folder / "q-2-0.pt"),
        q_32k_l47=q_digest(folder / "q-4-47.pt"),
        variant=meta.get("variant"),
        stage=meta.get("stage"),
        binary=meta.get("binary"),
        hits=a.get("pv"),
        graph_replays=127,
        forced_tokens=128,
    )


def audit(base, heldout, live, capture, checks, front=None):
    desc = origin(capture)
    csrc = read(capture / "run.json")["args"]
    assert Path(csrc[csrc.index("--capture-to") + 1]).resolve() == live.resolve()
    result = {"live_capture_board": desc["pci"], "source": desc["source"]["pv_capture.py"], "probes": {}}
    for name, out in checks.items():
        previous = inspect(base if name == "base" else heldout / name, name, False)
        current = inspect(live / name, name, True, front is not None)
        assert int(desc["pci"][5:7], 16) == current["bus"]
        assert (
            current["binary"] == sha(capture / "pv_wave.so")
            and current["stage"] == desc["source"]["pv_stage.py"]
        )
        run = read(out / "run.json")["args"]
        proof = origin(out)
        assert proof["pci"] == desc["pci"] and proof["image"] == desc["image"]
        assert Path(run[run.index("--inputs") + 1]).resolve() == (live / name).resolve()
        op = read(out / "op.json")
        assert op["verified"] and op["binary"] == current["binary"] and op["stage"] == current["stage"]
        assert op["args"]["variants"] == [current["variant"]]
        lengths = range(1 if front else 2, 5)
        assert {(t["keys"], t["layer"], t["dtype"]) for t in op["tests"]} == {
            (s, l, "bf16") for s in (8192 * i for i in lengths) for l in range(48)
        }
        early = current["q_16k_l0"] == previous["q_16k_l0"]
        if front:
            fm = read(front / name / "inputs.json")
            assert fm["complete"] and fm["first_only"] and fm["input_hash"] == PROBES[name]
            assert fm["diagnostic_only"]["audit"]["graph_replays"] == 127
            for key, where in ((previous, front), (current, live)):
                key["q_8k_l0"] = q_digest(where / name / "q-1-0.pt")
            assert previous["q_8k_l0"] == current["q_8k_l0"]
        late = current["q_32k_l47"] == previous["q_32k_l47"]
        if not previous["input_hash"]:
            assert early
        result["probes"][name] = dict(
            frozen=previous,
            live=current,
            earliest_identical=early,
            final_identical=late,
            op=sha(out / "op.json"),
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("output", "source_base", "heldout", "live", "capture", *PROBES):
        parser.add_argument(field, type=Path)
    parser.add_argument("--first-folder", type=Path)
    a = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    payload = audit(
        a.source_base, a.heldout, a.live, a.capture, {n: getattr(a, n) for n in PROBES}, a.first_folder
    )
    with a.output.open("x") as f:
        json.dump(payload, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        "Early/late Q identical to frozen",
        {k: (v["earliest_identical"], v["final_identical"]) for k, v in payload["probes"].items()},
    )
