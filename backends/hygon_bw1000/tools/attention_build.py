"""Pin the tested variant 123 to the model. Run on the host, outside timing."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

from compare import op_row

LIB = "libbw1000-attention-wave-fragment-pairs.so"
SOURCE = "attention_wave_fragment_pairs.hip"
RECEIPT = "attention-build.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def receipt(run):
    op_row(run, "attention", False)
    return {"source": digest(run / SOURCE), "binary": digest(run / LIB),
            "report": digest(run / "attention.json"), "device": (run / "device.txt").read_text().split()[0]}


def main():
    action, directory, *args = sys.argv[1:]
    out = Path(directory)
    if action == "record":
        (out / RECEIPT).write_text(json.dumps(receipt(out), indent=2) + "\n")
    elif action == "stage":
        tested = Path(args[0])
        data = receipt(tested)
        if data != json.loads((tested / RECEIPT).read_text()) or data["source"] != digest(out / SOURCE):
            raise SystemExit("Stale source, library or operator result. Rebuild and rerun attention.")
        shutil.copyfile(tested / LIB, out / LIB)
        if digest(out / LIB) != data["binary"]:
            raise SystemExit("Candidate copy mismatch")
        shutil.copyfile(tested / RECEIPT, out / RECEIPT)
    elif action == "verify":
        used = json.loads((out / "attention-loaded.json").read_text())
        if used != {"variant": 123, "keys": 32768, "binary": digest(out / LIB)}:
            raise SystemExit(f"Unexpected worker dispatch: {used}")
        print("Verified 32K Attention", used)
    else:
        raise SystemExit(action)


if __name__ == "__main__":
    main()
