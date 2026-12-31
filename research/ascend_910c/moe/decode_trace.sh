#!/usr/bin/env bash
# Export raw NPU operator tables in a CPU-only container.
set -euo pipefail
umask 077
result=$(realpath -e "$1")
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --network none --runtime=runc --cpus=3 --pull=never \
    -e OMP_NUM_THREADS=1 -v "$result:/result" -i --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    exec python3 -B -
    ' <<'PY'
from pathlib import Path
from torch_npu.profiler.profiler import analyse

if __name__ == '__main__':
    captures = list(Path("/result").glob("trace*-layer*/*_ascend_pt"))
    assert len(captures) >= 2
    for p in captures:
        f = p / "ASCEND_PROFILER_OUTPUT/kernel_details.csv"
        if not f.exists():
            analyse(profiler_path=str(p), max_process_number=2, export_type=["text"])
        assert f.is_file(), f
        print("EXPORTED", f)
PY
