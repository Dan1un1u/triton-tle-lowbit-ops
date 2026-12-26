#!/usr/bin/env bash
# Standalone HBM counter calibration, V-read A/B and independent graph timing.
set -euo pipefail
umask 077
if (( $# != 2 )); then
  echo "Usage: run_traffic.sh NEW_PRIVATE_DIRECTORY LIVE_TENSORS_DIRECTORY" >&2
  exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
trial=$(realpath -m "$1")
export PV_STATES
PV_STATES=$(realpath "$2")
for idx in 99 147 166; do test -s "$PV_STATES/tail-layer-$idx.pt"; done
python3 -B "$here/replay_case.py" safe "$trial" prepare
work=$trial/run
lab=$here/lab.sh
native=$trial/source/benchmarks/kunlun_p800/build_native.sh
cp "$here"/{traffic_layers.py,traffic_control.py,release_test.py,pack_v_trial.py,hbm_control.py,hbm_control.xpu,bus_timing.py} "$work/"
python3 -B "$here/pack_v_trial.py" "$work"
bash "$native" "$work" p800_pack_v_trial hbm_control
mkdir "$work/arms"
cp "$work/long_variant/p800_history_640_depth3.xpubin" "$work/arms/pinned.xpubin"
cp "$work/p800_pack_v_trial.xpubin" "$work/arms/packed.xpubin"
export PV_TRACE_METRICS=memory P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-3600}
PV_TRACE=known bash "$lab" profile "$work" traffic_control.py control.json
PV_TRACE=directions bash "$lab" profile "$work" hbm_control.py
PV_TRACE=widthv bash "$lab" profile "$work" traffic_layers.py --input /states --repeat 8
bash "$lab" run "$work" bus_timing.py --input /states
for name in known directions widthv; do
    label=$name
    if [[ $name == directions ]]; then label=direct; fi
    python3 -B "$here/cache_metrics.py" "$work/traces/$name.device.json" "$work/$label-cache.json"
done
python3 -B "$here/traffic_summary.py" "$work" "$trial/cache.json"
