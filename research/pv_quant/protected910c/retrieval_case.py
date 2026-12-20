"""Build a single private 32K retrieval fixture from the deployed tokenizer."""

import base64
import json
import struct
import subprocess
import sys
from hashlib import sha256
from pathlib import Path


def create(index):
    from longbench import tokenizer
    from recall import example

    tok = tokenizer()
    ids, _, positions = example(tok, index)
    line = (
        "Row 0000 | value 467121\n",
        "第0000条，编号 467121。\n",
        '<item key="0000" value="467121"/>\n',
    )[index % 3]
    width = len(tok.encode(line, add_special_tokens=False))
    assert len({p % width for p in positions}) == 1
    raw = struct.pack("<32768I", *ids)
    record = {
        "ids": base64.b64encode(raw).decode(),
        "sha256": sha256(raw).hexdigest(),
        "width": width,
        "start": positions[0] % width,
    }
    print("RETRIEVAL_CASE " + json.dumps(record))


def deploy(index, folder, project):
    if index not in range(216):
        raise ValueError(index)
    here = Path(__file__).resolve().parent
    proc = subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--runtime=runc",
            "--network",
            "none",
            "--ipc=private",
            "--pull=never",
            "-e",
            "TORCH_DEVICE_BACKEND_AUTOLOAD=0",
            "-e",
            "OPENBLAS_NUM_THREADS=1",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "PYTHONDONTWRITEBYTECODE=1",
            "-v",
            f"{here}:/src:ro",
            "-v",
            f"{project}/models/float:/models/float:ro",
            "-w",
            "/src",
            "--entrypoint",
            "python3",
            "local/flagos-qwen3-int8:ascend-flagtree-2507",
            "retrieval_case.py",
            str(index),
        ],
        check=True,
        stdout=subprocess.PIPE,
    )
    [line] = [x for x in proc.stdout.splitlines() if x.startswith(b"RETRIEVAL_CASE ")]
    data = json.loads(line.split(maxsplit=1)[1])
    raw = base64.b64decode(data["ids"], validate=True)
    assert len(raw) == 32768 * 4 and sha256(raw).hexdigest() == data["sha256"]
    with (folder / "panel-prompt.bin").open("xb") as stream:
        stream.write(raw)
    return {
        "retrieval_case": index,
        "panel_prompt": data["sha256"],
        "row_width": data["width"],
        "row_offset": data["start"],
    }


if __name__ == "__main__":
    create(int(sys.argv[1]))
