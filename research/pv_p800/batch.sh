#!/usr/bin/env bash
# Exploratory A/B on the same two tensors. The input file is changed only
# on the private study checkout, before preparation. Retain each build.
set -euo pipefail
folder=$(realpath -m "$1")
shift
here=$(cd "$(dirname "$0")" && pwd)
bench=$(cd "$here/../../benchmarks/kunlun_p800" && pwd)
stem=p800_history_640_depth3
mkdir "$folder"
bash "$here/lab.sh" prepare "$folder/test"
mkdir "$folder/test/arms"
for spec in "$@"; do
    read -r -a options <<< "$spec"
    key=${options[0]}
    [[ $key =~ ^[a-zA-Z0-9_-]+$ ]]
    python3 "$here/select_plan.py" "${options[@]:1}"
    bash "$bench/replay.sh" prepare "$folder/$key"
    bash "$bench/build_native.sh" "$folder/$key" "$stem"
    cp "$folder/$key/long_variant/$stem.xpubin" "$folder/test/arms/$key.xpubin"
    cp "$folder/$key/p800_pv_config.hpp" "$folder/test/arms/$key.hpp"
done
bash "$here/lab.sh" run "$folder/test" probe_history.py
