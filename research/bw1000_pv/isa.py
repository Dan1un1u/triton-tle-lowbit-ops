"""Report static assembly evidence. Counts include cold branches, never dynamic time."""

import collections
import hashlib
import json
import re
import sys
from pathlib import Path


def details(path):
    data = Path(path).read_bytes()
    text = data.decode()
    result = []
    for section in text.split("; -- Begin function ")[1:]:
        label = section.splitlines()[0].strip()
        if ".amdhsa_kernel" not in section:
            continue
        counts = collections.Counter(
            re.findall(
                r"^\s*([vs]_[a-z0-9_]+|(?:global|flat|buffer|ds|scratch)_[a-z0-9_]+)\s", section, re.M
            )
        )

        def count(*prefixes):
            return sum(v for k, v in counts.items() if k.startswith(prefixes))

        item = {
            k: int(v)
            for k, v in re.findall(
                r"^; (NumSgprs|NumVgprs|ScratchSize|Occupancy|LDSByteSize|codeLenInByte)[:= ]+(\d+)",
                section,
                re.M,
            )
        }
        item.update(
            label=label,
            mmac={k: v for k, v in counts.items() if k.startswith("v_mmac")},
            lds_read=count("ds_read"),
            lds_write=count("ds_write"),
            barriers=count("s_barrier"),
            waitcnt=count("s_waitcnt"),
            global_load=count("global_load", "flat_load", "buffer_load"),
            v_perm=count("v_perm"),
            bpermute=count("ds_bpermute"),
            exponential=count("v_exp"),
        )
        result.append(item)
    if not result:
        raise ValueError("No amdhsa kernel found")
    return {"assembly_sha256": hashlib.sha256(data).hexdigest(), "kernels": result}


if __name__ == "__main__":
    print(json.dumps(details(sys.argv[1]), indent=2))
