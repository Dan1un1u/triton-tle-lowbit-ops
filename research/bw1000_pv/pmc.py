"""Gather device counters on independent graph replays of the exact main kernels.

Preparation is deliberately excluded from the counter region. The outputs must
be bitwise identical to the full operator in the same process. Tensor snapshots
are confined to the private container tmpfs and never accompany the report.
"""

import argparse
import csv
import ctypes as ct
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

METRICS = {
    "waves": "SQ_WAVES SQ_INSTS_VMEM_RD SQ_INSTS_VMEM_WR SQ_INSTS_LDS",
    "lds": "SQ_WAVES SQ_WAIT_INST_LDS SQ_LDS_BANK_CONFLICT GRBM_GUI_ACTIVE",
    "read": "FetchSize",
    "write": "WriteSize",
    "cache": "TCC_HIT_sum TCC_MISS_sum",
    "issue": "SQ_WAVES SQ_INSTS_VALU SQ_INSTS_SALU",
}


def dump(directory, variants):
    import torch
    from operator_base import Fixture
    from pv_op import Candidate
    from pv_stage import Native

    torch.set_num_threads(4)
    assert torch.cuda.device_count() == 1
    f = Fixture(47, 32768, torch.float16, vendor=False)
    lib = Native()

    def save(t):
        assert t.is_contiguous()
        return t.view(-1).view(torch.uint8).cpu().numpy().tobytes()

    def store(tensors):
        blobs = []
        for t in tensors:
            data = save(t)
            key = hashlib.sha256(data).hexdigest()
            if not (directory / key).exists():
                (directory / key).write_bytes(data)
            blobs.append(key)
        return blobs

    old = f.frozen(True)
    size = old.numel() * old.element_size()
    record = dict(
        library=lib.digest,
        stage=lib.source,
        size=size,
        frozen=hashlib.sha256(Path(f.lib._name).read_bytes()).hexdigest(),
        ops=[],
    )

    def append(variant, ops, out):
        record["ops"].append(
            dict(
                variant=variant,
                data=store([f.geometry, *ops]),
                expected=hashlib.sha256(save(out)).hexdigest(),
            )
        )

    append(123, f.operands, old)
    for v in variants:
        case = Candidate(f, lib, 256, v)
        image = case().clone()
        assert int(case.flags.sum()) == 0 and torch.equal(image, case(False))
        append(v, case.prepared, image)
    (directory / "source.json").write_text(json.dumps(record))
    return record


def replay(source):
    doc = json.loads(source.read_bytes())
    base = source.parent
    hip = ct.CDLL("/opt/dtk/lib/libamdhip64.so", mode=ct.RTLD_GLOBAL)
    v = ct.c_void_p

    def runtime(name, *args):
        rc = getattr(hip, name)(*args)
        if rc:
            raise RuntimeError(f"{name}: HIP {rc}")

    def alloc(size):
        out = v()
        runtime("hipMalloc", ct.byref(out), ct.c_size_t(size))
        return out

    def upload(key):
        data = (base / key).read_bytes()
        assert hashlib.sha256(data).hexdigest() == key
        out = alloc(len(data))
        runtime("hipMemcpy", out, ct.c_char_p(data), ct.c_size_t(len(data)), 1)
        return out

    count = ct.c_int()
    runtime("hipGetDeviceCount", ct.byref(count))
    assert count.value == 1
    stream = v()
    runtime("hipStreamCreateWithFlags", ct.byref(stream), 1)
    out = alloc(doc["size"])
    flags = alloc(4 * 4096)
    old = ct.CDLL("/work/libbw1000-attention-wave-fragment-pairs.so")
    candidate = ct.CDLL("/work/pv_wave.so")
    x = ct.c_float(128**-0.5 * math.log2(math.e))
    jobs = []
    for case in doc["ops"]:
        data = [upload(key) for key in case["data"]]
        var = case["variant"]
        lib = old if var == 123 else candidate
        assert (
            hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
            == doc["frozen" if var == 123 else "library"]
        )
        if var == 123:
            fn = old.bw1000_attention_wave_geometry
            args = (*data, out, v(), 65536, 32768, x, stream, 123, 0)
        else:
            fn = candidate.bw_pv
            args = (*data, out, flags, 32768, 256, 0, x, stream, var, v())
        assert fn(*args) == 0
        runtime("hipStreamSynchronize", stream)
        graph, exe = v(), v()
        runtime("hipStreamBeginCapture", stream, 0)
        assert fn(*args) == 0
        runtime("hipStreamEndCapture", stream, ct.byref(graph))
        runtime("hipGraphInstantiate", ct.byref(exe), graph, v(), v(), ct.c_size_t(0))
        jobs.append((case, exe))
    for i in range(4):
        for case, exe in jobs if i % 2 == 0 else reversed(jobs):
            runtime("hipGraphLaunch", exe, stream)
            runtime("hipStreamSynchronize", stream)
            if i == 3:
                buf = ct.create_string_buffer(doc["size"])
                runtime("hipMemcpy", buf, out, ct.c_size_t(doc["size"]), 2)
                assert hashlib.sha256(buf.raw).hexdigest() == case["expected"], case["variant"]
    print("GRAPH_OUTPUT_OK", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--variants", nargs="+", type=int, required=True)
    p.add_argument("--passes", nargs="+", choices=METRICS, default=list(METRICS))
    args = p.parse_args()
    assert __debug__
    profiler = Path("/opt/dtk/rocprofiler/bin/rocprof")
    with tempfile.TemporaryDirectory(dir="/dev/shm") as name:
        base = Path(name)
        data = dump(base, args.variants)
        output = {k: v for k, v in data.items() if k != "ops"}
        output.update(
            variants=[x["variant"] for x in data["ops"]],
            output=[x["expected"] for x in data["ops"]],
            passes={},
        )
        source = base / "source.json"
        launch = [sys.executable, "-B", "/work/pmc.py", "--replay", str(source)]
        subprocess.run(launch, check=True, timeout=90)
        for label in args.passes:
            group = METRICS[label]
            table = base / (label + ".csv")
            config = base / (label + ".txt")
            config.write_text("pmc : " + group + "\n")
            job = subprocess.run(
                [str(profiler), "-i", str(config), "-o", str(table), "-d", str(base), *launch],
                cwd=base,
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=180,
            )
            print("pass", label, job.returncode, job.stdout[-500:], flush=True)
            item = dict(metrics=group, code=job.returncode, verified="GRAPH_OUTPUT_OK" in job.stdout)
            output["passes"][label] = item
            if table.exists():
                rows = list(csv.DictReader(table.open()))
                print(label, len(rows), list(rows[0])[:17] if rows else [], flush=True)
                # Keep counter values and compiler resource counts only.
                item["rows"] = [
                    {
                        k: s
                        for k, s in row.items()
                        if k
                        in set(group.split())
                        | {"KernelName", "Index", "grd", "wgr", "lds", "scr", "vgpr", "sgpr", "wave_size"}
                    }
                    for row in rows
                ]
            Path("counters.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--replay":
        replay(Path(sys.argv[2]))
    else:
        main()
