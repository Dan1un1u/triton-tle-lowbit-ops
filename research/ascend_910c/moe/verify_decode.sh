#!/usr/bin/env bash
# Inputs are the decode subdirectories of two --mode decode jobs.
# Only aggregate quantities go into the two JSON files.
set -euo pipefail
umask 077
here=$(dirname "$(realpath -e "$0")")
before=$(realpath -e "$1")
candidate=$(realpath -e "$2")
model=$(realpath -e "$3")
[[ "$before" != "$candidate" ]]
for k in 0 1; do
    test -s "$before/rank$k.pt"
    test -s "$candidate/rank$k.pt"
done
test -f "$model/model.safetensors.index.json"
mkdir "$4"
results=$(realpath -e "$4")
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --runtime=runc --network none --cpus=2 --pull never \
    -v "$candidate:/rows:ro" -v "$before:/old:ro" -v "$here:/src:ro" \
    -v "$results:/out" -v "$model:/model:ro" --entrypoint /usr/bin/env "$image" \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 bash -ec '
        python3 -B /src/decode_compare.py /old /rows --output /out/compare.json
        python3 -B /src/decode_reference.py /model /rows /out/reference.json
    '
