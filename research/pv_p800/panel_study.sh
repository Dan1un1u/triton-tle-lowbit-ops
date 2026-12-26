#!/usr/bin/env bash
# Untimed setup, then paired K640 measurements in an isolated scratch checkout.
set -euo pipefail
umask 077
mode=${1:?drain or saturation}
root=$(realpath -m "${2:?new private output directory}")
anchor=$(realpath "${3:?safe capture or bound spot directory from replay_case}")
src=$(cd "$(dirname "$0")/../.." && pwd)
stem=p800_history_640_depth3
case "$root/" in
  "$src/"*|"$anchor/"*) echo "Keep this trial outside the input trees." >&2; exit 2 ;;
esac
case "$mode" in
  drain)
    test -s "$anchor/run/stack.json"
    test -d "$anchor/run/live-tensors"
    modes=(ordinary alias stream pipe split)
    base=ordinary
    ;;
  saturation)
    for task in hotpot lookup squad; do
        test -s "$anchor/qa-$task.json"
    done
    modes=(127 160 192 254)
    base=127
    ;;
  *) exit 2 ;;
esac
test -z "$(git -C "$src" status --porcelain --untracked-files=no)" || {
    echo "Start with the committed research revision." >&2; exit 1
}
mkdir "$root"
git clone -q --no-hardlinks --no-checkout "$src" "$root/src"
cd "$root/src"
git checkout -q --detach "$(git -C "$src" rev-parse HEAD)"
git rev-parse HEAD > "$root/commit"
h=research/pv_p800
lab="$h/lab.sh"
bench=benchmarks/kunlun_p800
native=src/lowbit_ops/backends/kunlun_p800/native
cp "$native/$stem.xpu" "$root/"
export P800_TIMEOUT_SECONDS=${P800_TIMEOUT_SECONDS:-18000}
python3 -B "$h/select_plan.py" pipeline --ew 1 --vs 2 --ps 6 --guard --bucket-repairs --early --evs 2 --eps 3 --head --dynamic --count 0 --fused-gain --peak-mass 1 --recent 2 --recent-layers 2 18 --recent-bias 4 --early-release --prepare-scale 1 --policy 29 --page-gain --head-rows --ordered-layers 2 4 10 14 22 --half-signal 2 --burst 3 --return-scores --short-scatter --ingress 3 --merge-repairs --targeted 8 --bind-rows
trial="$root/$base"
for arm in "${modes[@]}"; do
    cp "$root/$stem.xpu" "$native/"
    case "$arm" in
      pipe|split) generate=drain_split ;;
      ordinary|alias|stream) generate=drain_sources ;;
      *) generate=saturate_sources ;;
    esac
    python3 -B "$h/$generate.py" "$arm"
    bash "$lab" prepare "$root/$arm" "$stem"
    mkdir -p "$trial/arms"
    cp "$root/$arm/long_variant/$stem.xpubin" "$trial/arms/$arm.xpubin"
done
cmp "$trial/arms/$base.xpubin" "$anchor/run/long_variant/$stem.xpubin"
sha256sum "$trial/arms/"*.xpubin > "$root/binaries"
if [[ "$mode" == saturation ]]; then
    for task in hotpot lookup squad; do
        PV_STATES="$anchor/run/qa-audit-$task" bash "$lab" run "$trial" saturate_bench.py \
          --out "paired-$task.json" --indices 144 191 {96..143} {145..190}
    done
    python3 -B "$h/saturation_summary.py" "$trial" "$anchor" "$root/saturation.json"
    exit
fi

export PV_STATES="$anchor/run/live-tensors"
bash "$lab" run "$trial" retire_bench.py --modes ordinary alias stream --out check.json --indices 144 191
bash "$lab" run "$trial" retire_bench.py --modes ordinary alias stream --out all.json
bash "$lab" run "$trial" retire_bench.py --modes ordinary stream pipe split --out split-all.json
for arm in ordinary alias stream; do
    d="$root/$arm"
    python3 -B "$h/drain_clock.py" "$d"
    bash "$bench/build_native.sh" "$d" p800_pv_drain_clock
    bash "$lab" run "$d" drain_times.py --out ticks.json
    for row in 144 191; do
        PV_TRACE="out$row" bash "$lab" profile "$d" trace_waves.py "$row" --replay
        python3 -B "$h/trace_union.py" "$d/traces/out$row.device.json" "$d/meter-$row.json"
    done
done
python3 -B "$h/drain_report.py" "$root" "$anchor/run/stack.json" "$root/drain.json" --extra
