#!/usr/bin/env bash
# Aggregate private 384-request records without installing NumPy on the host.
set -euo pipefail
umask 077
lab=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "$lab/../../benchmarks/kunlun_p800/runtime.sh"
if (( $# < 3 )) || [[ $2 != bf16=* || $3 != w8a8=* ]]; then
    echo 'Usage: bash stage_offline.sh NEW_DIR bf16=FILE w8a8=FILE [arm=FILE ...]' >&2
    exit 2
fi
out=$(realpath -m -- "$1")
shift
mounts=()
items=()
declare -A used
for specification in "$@"; do
    tag=${specification%%=*}
    if [[ ! $tag =~ ^[A-Za-z][A-Za-z0-9_-]*$ || $tag == "$specification" ]]; then
        echo 'Expected a label and one input file per arm' >&2
        exit 2
    fi
    if [[ -v "used[$tag]" ]]; then
        echo "Duplicate label $tag" >&2
        exit 2
    fi
    used[$tag]=1
    input=$(realpath -e -- "${specification#*=}")
    [[ -f $input && -s $input && $input != *:* ]] || exit 2
    mounts+=(-v "$input:/inputs/$tag.json:ro")
    items+=("$tag=/inputs/$tag.json")
done
p800_verify_environment
[[ $out != *:* && $lab != *:* ]] || exit 2
mkdir -- "$out"
docker run --rm --network none --pull=never --read-only --tmpfs /tmp:rw,noexec,nosuid,size=32m \
    --user "$(id -u):$(id -g)" --cap-drop=ALL --security-opt=no-new-privileges \
    -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=1 \
    -v "$lab/evidence.py:/lab/evidence.py:ro" -v "$lab/stage_results.py:/lab/stage_results.py:ro" \
    "${mounts[@]}" -v "$out:/results:rw" \
    --entrypoint /root/miniconda/envs/python310_torch29_cuda/bin/python \
    "$P800_IMAGE" -B /lab/stage_results.py /results/ledger.json /results/stage.json "${items[@]}"
