#!/bin/bash
set -euo pipefail
project=$(realpath -- "$1")
image=local/flagos-qwen3-int8:ascend-flagtree-2507
expected=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
[[ -f "$project/.flagos-qwen3-int8" ]]
for tool in docker timeout flock npu-smi python3; do command -v "$tool" >/dev/null; done
[[ $(docker image inspect "$image" -f '{{.Id}}') == "$expected" ]]
npu-smi info -m | awk '
    $1 == 1 && $2 == 0 && $3 == 2 {a=1}
    $1 == 1 && $2 == 1 && $3 == 3 {b=1}
    END {exit !(a && b)}
'
for chip in 0 1; do
  npu-smi info -t proc-mem -i 1 -c "$chip" | grep -F 'No process in device.' >/dev/null
done
timeout --kill-after=15s 150s docker run --rm -i --runtime=ascend --pull=never \
  --name flagos-910c-migration-env-20261202 --label flagos.project=qwen3-int8-2507 \
  --network none --ipc=private --shm-size=8g -e ASCEND_VISIBLE_DEVICES=2,3 -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
  -e USE_FLAGGEMS=0 -e OMP_NUM_THREADS=1 -e PYTHONDONTWRITEBYTECODE=1 -e TASK_QUEUE_ENABLE=0 \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro -v /usr/local/sbin/npu-smi:/usr/local/sbin/npu-smi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro -v "$project/models:/models:ro" \
  --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH=/opt/flagos-flagtree:$PYTHONPATH
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
    python3 -u -
  ' <<'FLAGOS_ENV_PY'
import importlib.metadata as md
import importlib.util
import json
from pathlib import Path
import torch
import torch_npu
import triton
import vllm

assert importlib.util.find_spec("vllm_ascend") is not None
print("torch", torch.__version__, "torch_npu", torch_npu.__version__, "triton", triton.__version__, "vllm", vllm.__version__, flush=True)
try:
    print("vllm_ascend", md.version("vllm-ascend"), flush=True)
except md.PackageNotFoundError:
    print("vllm_ascend module", importlib.util.find_spec("vllm_ascend").origin, flush=True)

assert torch.npu.device_count() == 2, torch.npu.device_count()
for die in (0, 1):
    torch.npu.set_device(die)
    tensor = torch.ones((16, 16), dtype=torch.float16, device=f"npu:{die}")
    result = torch.mm(tensor, tensor).cpu()
    assert (result == 16).all().item()
    print(f"logical die {die}: FP16 GEMM passed", flush=True)

for name in ("float", "int8"):
    root = Path("/models") / name
    cfg = json.loads((root / "config.json").read_text())
    indexes = sorted(root.glob("*.safetensors.index.json"))
    expected = set()
    for index in indexes:
        expected.update(json.loads(index.read_text())["weight_map"].values())
    if not expected:
        expected = {p.name for p in root.glob("*.safetensors")}
    assert expected and all((root / shard).stat().st_size > 0 for shard in expected), name
    print(f"{name}: {cfg.get('model_type')} safetensors shards={len(expected)}")
FLAGOS_ENV_PY
