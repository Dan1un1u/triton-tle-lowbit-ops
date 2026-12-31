#!/usr/bin/env bash
# Questions/outputs/labels remain on this host. Only write aggregate records and hashes.
set -euo pipefail
umask 077
here=$(dirname "$(realpath "$0")")
root=$(realpath -e "$1")
suite=$(realpath -e "$2")
arm=$3
dest=$(realpath -m "$4")
[[ ! -e "$dest" && "$dest" == *.json && -d "$(dirname "$dest")" ]]
case "$arm" in
    bf16|w8a8) data="$root/c8-decode-host-reference-v1/bf16-after/default"; name=bf16.json ;;
    *) data="$root/c8-decode-host-compat-v2/w8a8/paired"; name=c8-result.json ;;
esac
test -s "$data/$name"
test -s "$data/answers.jsonl"
template=$(dirname "$(dirname "$(dirname "$(cat "$P/prepare_bound_timing.path")")")")
project=$(dirname "$(dirname "$template")")
image=sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a
docker run --rm --runtime=runc --cpus 2 --network none --pull=never \
    -v "$here:/verify:ro" -v "$data:/answers:ro" -v "$suite:/panel:ro" \
    -v "$project/models/float/tokenizer.json:/tokenizer.json:ro" \
    -v "$(dirname "$dest"):/summary" --entrypoint /usr/bin/env "$image" \
    python3 -B /verify/score_panel.py "/answers/$name" /panel /tokenizer.json "$arm" "$BOARD" "/summary/$(basename "$dest")"
