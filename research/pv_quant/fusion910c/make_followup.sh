#!/usr/bin/env bash
set -euo pipefail
umask 077
F=$(dirname "$(realpath "$0")")
A=$(realpath -e "$1")
model=$(realpath -e "$2")
dest=$(realpath -e "$3")
prev=$(realpath -e "$4")
test -s "$model/tokenizer.json"
test -s "$prev/fresh1/inputs/manifest.json"
[[ ! -e "$dest/fresh512a" && ! -e "$dest/fresh512b" ]]
image=local/flagos-qwen3-int8:ascend-flagtree-2507
[[ $(docker image inspect --format '{{.Id}}' "$image") == sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a ]]
docker run --rm --runtime=runc --network none --pull=never --ipc private --cpus 1 \
    -e TOKENIZERS_PARALLELISM=false -v "$F:/src:ro" \
    -v "$A/qa_public:/archive/qa_public:ro" -v "$A/qa32/inputs:/archive/qa32/inputs:ro" \
    -v "$A/fresh1:/archive/fresh1:ro" -v "$model/tokenizer.json:/tok.json:ro" \
    -v "$prev/fresh1/inputs:/prior/fresh1/inputs:ro" -v "$dest:/out" --entrypoint /bin/bash "$image" -c '
    set -eo pipefail
    source /usr/local/Ascend/cann-9.0.0/set_env.sh
    export PYTHONPATH=/opt/flagos-flagtree:/src:$PYTHONPATH
    python3 -B /src/build_followup.py /archive /tok.json /prior /out'
for arm in fresh512a fresh512b; do
    for tag in native1 keyScale1 vcal1; do ln -s "$A/$tag" "$dest/$arm/$tag"; done
done
