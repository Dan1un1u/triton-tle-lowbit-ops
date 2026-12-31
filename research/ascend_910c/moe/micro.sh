#!/usr/bin/env bash
# Use one physical 910C. Run in a fresh device container, no external network.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
board=${BOARD:?select one free device}
j=$(realpath -e "${J:?bound template root}")
baseline=$(realpath -e "${B:?immutable input directory}")
routes=$(realpath -e "$1")
columns=$(realpath -e "$2")
mkdir "$3"
result=$(realpath -e "$3")
if [[ -n "${MOE_SEED_CACHE:-}" ]]; then
    # Only a private earlier capture on the same SDK. Linkers still validate pins.
    cp -a --reflink=auto "$MOE_SEED_CACHE" "$result/cache"
fi
shift 3
[[ "$board" =~ ^[0-7]$ ]]
project=$(dirname "$(dirname "$j")")
test -d "$project/logs"
mounts=()
for opt in "$@"; do
    if [[ "$opt" == "--router" || "$opt" == "--router-dot" || "$opt" == "route16" ]]; then
        mounts=(-v "$project/models/int8:/model:ro")
    elif [[ "$opt" == "--norm" ]]; then
        samples=$(realpath -e "${MOE_NORM_INPUT:?post-Attention norm snapshot required}")
        mounts=(-v "$samples:/norm:ro")
    elif [[ "$opt" == "--decode-stack" ]]; then
        samples=$(realpath -e "${MOE_DECODE_INPUT:?set the terminal Decode snapshot}")
        mounts=(-v "$samples:/decode:ro" -v "$project/models/float:/float:ro" -v "$project/models/int8:/model:ro")
    elif [[ "$opt" == "--decode-vendor" ]]; then
        samples=$(realpath -e "${MOE_DECODE_INPUT:?set the terminal Decode snapshot}")
        mounts=(-v "$samples:/decode:ro" -v "$project/models/float:/float:ro")
    elif [[ "$opt" == "--decode-mlp" ]]; then
        samples=$(realpath -e "${MOE_DECODE_INPUT:?set the terminal Decode snapshot}")
        mounts=(-v "$samples:/decode:ro" -v "$project/models/int8:/model:ro")
    elif [[ "$opt" == "--vendor" ]]; then
        mounts=(-v "$project/models/float:/float:ro")
    fi
done
if [[ -n "${MOE_READ_PROOF:-}" ]]; then
    proof=$(realpath -e "$MOE_READ_PROOF")
    test -f "$proof/sim.json"
    mounts+=(-v "$proof:/read-proof:ro")
fi
if [[ -n "${MOE_GATE_OBJECTS:-}" ]]; then
    gates=$(realpath -e "$MOE_GATE_OBJECTS")
    proofs=$(realpath -e "${MOE_GATE_SIM:?provide the matching simulator output}")
    test -f "$gates/cases.json"
    mounts+=(-v "$gates:/gate-band:ro" -v "$proofs:/gate-sim:ro")
fi
if [[ -n "${MOE_REFERENCE_211:-}" ]]; then
    ref=$(realpath -e "$MOE_REFERENCE_211")
    test -s "$ref/index.json"
    mounts+=(-v "$ref:/ref211:ro")
fi
if [[ -n "${MOE_MIXED_DOWN:-}" ]]; then
    stripes=$(realpath -e "$MOE_MIXED_DOWN")
    test -f "$stripes/index.json"
    mounts+=(-v "$stripes:/stripes:ro")
fi
exec 9>>"$project/logs/pv-private-board-$board.lock"
flock -n 9
python3 -B "$here/orbit_board.py" "$board"
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --runtime=ascend --pull=never --network none --ipc=private --shm-size=8g \
  -e ASCEND_VISIBLE_DEVICES="$((2*board)),$((2*board+1))" -e ASCEND_RT_VISIBLE_DEVICES=0,1 \
  -e FLAGOS_PHYSICAL_BOARD="$board" -e USE_FLAGGEMS=0 -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 \
  -e FLAGOS_PREFILL_CHUNK=32768 -e TASK_QUEUE_ENABLE=0 -e PYTHONDONTWRITEBYTECODE=1 \
  -e TRITON_CACHE_DIR=/result/cache \
  "${mounts[@]}" -v "$here:/src:ro" -v "$result:/result" -v "$routes:/routes:ro" -v "$columns:/columns:ro" \
  -v "$baseline:/mid-ab:ro" -v "$j/prefill-fixpipe:/prefill-fixpipe:ro" \
  -v "$j/tle-grouped-gemm-live-route-v2-input:/gemm-base:ro" \
  -v "$j/tle-grouped-gemm-mte3-fused-meta-input:/gemm-meta:ro" \
  -v "$j/tle-grouped-gemm-mte3-meta-clear-input:/gemm-clear:ro" \
  -v "$j/tle-decode-down-route-ids-input:/down-probe:ro" \
  -v "$j/tle-decode-route-single-token-v2-input:/route-probe:ro" \
  -v "$j/tle-decode-projection-tails-v2-input:/proj-probe:ro" \
  -v "$j/profile-32k-gate-native-cube-double-buffer-v1:/native-gate:ro" \
  -v "$j/profile-32k-native-expert-down-cube-v1:/native-down:ro" \
  --entrypoint /bin/bash "$image" -c '
      set -eo pipefail
      cd /result
      source /usr/local/Ascend/cann-9.0.0/set_env.sh
      export PYTHONPATH="/src:/mid-ab:/gemm-base:/down-probe:/route-probe:/proj-probe:/gemm-meta:/gemm-clear:/opt/flagos-flagtree${PYTHONPATH:+:$PYTHONPATH}"
      vendor=/vllm-workspace/vllm-ascend/vllm_ascend/_cann_ops_custom/vendors/custom_transformer
      export ASCEND_CUSTOM_OPP_PATH="$vendor${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
      export LD_LIBRARY_PATH="$vendor/op_api/lib:$LD_LIBRARY_PATH"
      exec torchrun --nproc_per_node=2 --master_addr 127.0.0.1 --master_port 29762 /src/micro.py "$@"
  ' bash "$@"
