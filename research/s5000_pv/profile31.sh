#!/usr/bin/env bash
# Diagnostic only. Compute 1.3 requires a contiguous device index. Present
# only the chosen idle physical card, with its actual PCI ID. No host install.
set -euo pipefail
cd "$(dirname "$0")/../.."
gpu=$1
run=$2
e=$3
g=$4
phase=${5:-history}
[[ $gpu =~ ^[0-9]+$ && $run =~ ^[a-z0-9_-]+$ && $phase =~ ^(history|suffix)$ ]]
root=${FLAGOS_S5000_ROOT:-/data/flagos-qwen3-s5000}
pv=research/s5000_pv
frozen="$root/baselines/qwen3-30b-s5000-20261206"
im=$(python3 -c 'import json;print(json.load(open("backends/mthreads_s5000/baselines/qwen3-30b-20261206/runtime-lock.json"))["image"]["id"])')
w=$(realpath -e "${PV_SCRATCH:?set private workspace}")
PV_FIXTURES=$(realpath -e "${PV_FIXTURES:?set projected fixture directory}")
mcup=$(realpath -e "${PV_MCU:?set extracted Moore Perf Compute 1.3.0 directory}")
pci=$(readlink -e "/sys/class/misc/mtgpu.$gpu/device")
[[ -c /dev/mtgpu.$gpu && -x $mcup/target-linux-x86_64/mcu ]]
test ! -e "$w/$run.mcu-rep"
test ! -e "$w/$run.log"
meta=$(mktemp -d "$w/device-view.XXXXXXXX")
mcu="/mcu/target-linux-x86_64/mcu"
function mrun(){
 mthreads-gmi -i "$gpu" -cf |grep -E "^$gpu[[:space:]]+MTT S5000.*[|]0%[[:space:]]+0MiB" || return 75
 local libs=()
 for f in /usr/lib/x86_64-linux-gnu/{libmusa.so.4.3.5,libmtperf_target.so,libmusa_dri_support.so*,libmusadebugger.so,libsrv_um_MUSA.so*,libufwriter_MUSA.so*,libusc_MUSA.so*} /usr/lib/libmtml.so /usr/bin/mthreads-gmi /usr/local/include/musa/mtml.bc;do
    if test -f "$f";then libs+=(-v "$f:$f:ro");fi
 done
 local card="" render="" node
 for node in "$pci"/drm/*;do
     case "${node##*/}" in
         renderD[0-9]*) render="/dev/dri/${node##*/}" ;;
         card[0-9]*) card="/dev/dri/${node##*/}" ;;
     esac
 done
 test -c "$card" && test -c "$render" || return 71
 test "$pci" = "$(readlink -f "/sys/class/drm/${render##*/}/device")" || return 72
 test "$pci" = "$(readlink -f "/sys/class/drm/${card##*/}/device")" || return 73
 local view="$meta/bus"
 local entry="$view/${pci##*/}"
 local miscv="$meta/node"
 mkdir -p "$miscv" "$view"
 test -L "$entry" || ln -s "$pci" "$entry"
 mkdir -p "$miscv/mtgpu.0"
 test "$(readlink -f "$entry")" = "$pci"
 docker run \
  --mount "type=bind,src=$miscv,dst=$pci/misc,readonly" \
  --mount "type=bind,src=$pci/misc/mtgpu.$gpu,dst=$pci/misc/mtgpu.0,readonly" \
  -v "$view:/sys/bus/pci/drivers/mtgpu:ro" --device="$render:$render:rw" --device="$card:$card:rw" \
  -v /usr/lib/firmware/mthreads:/usr/lib/firmware/mthreads:ro -v /usr/lib/libmtml.so:/usr/lib/libmtml.so.1:ro "${libs[@]}" \
  --rm --device="/dev/mtgpu.$gpu:/dev/mtgpu.0:rw" --pull=never --network none --runtime=runc --shm-size=6g \
  -e MTHREADS_VISIBLE_DEVICES=0 -e MTHREADS_DRIVER_CAPABILITIES=compute,utility -e MUSA_VISIBLE_DEVICES=0 \
  -e PV_GPU="$gpu" -e PYTHONPATH=/flagtree:/repo:/repo/backends/mthreads_s5000/tools:/repo/research/s5000_pv \
  -e PYTHONDONTWRITEBYTECODE=1 -e TRITON_CACHE_DIR=/work/tcache-"$gpu" -e OMP_NUM_THREADS=6 \
  -v "$frozen/overlay:/flagtree:ro" -v "$PV_FIXTURES:/fixtures:ro" -v "$PWD:/repo:ro" -v "$w:/work" \
  -v "$mcup:/mcu:ro" -w /repo/research/s5000_pv --entrypoint "$mcu" "$im" "$@"
}


filter='regex:.*(history_q160|tail|prepare|page_stats|affine).*'
metrics=ddr__read_bytes.sum,ddr__write_bytes.sum,ddr__throughput.avg.pct_of_peak_sustained_elapsed,gpu__time_duration.max,launch__block_size,launch__mp_count,launch__grid_size,launch__registers_per_thread,launch__shared_mem_per_block_dynamic,launch__stack_size,launch__waves_per_multiprocessor,l1__sector_hit_rate.pct,l2pu__sector_hit_rate.pct,l2pu__tme_read_l2_byte.avg,l2pu__tme_write_l2_byte.avg,llc__sector_hit_rate.pct,mp__cycles_active.max,mp__cycles_elapsed.max,mp__data_bank_conflicts_shared_mem.sum,mp__memory_throughput.avg.pct_of_peak_sustained_elapsed,mp__fp32_throughput.avg,mp__tc_fp32_throughput.avg,mp__tc_fp32_peak_throughput.avg,mp__throughput.avg.pct_of_peak_sustained_elapsed,mp__warp_inst_num_lma.sum
if [[ $phase == suffix ]];then
    filter='regex:.*(causal_q96|prefill_pack_paged|prepare).*'
    metrics=ddr__read_bytes.sum,ddr__write_bytes.sum,gpu__time_duration.max,launch__grid_size,launch__registers_per_thread,launch__stack_size,mp__data_bank_conflicts_shared_mem.sum,mp__throughput.avg.pct_of_peak_sustained_elapsed
fi
mrun -o "/work/$run" -k "$filter" --metrics "$metrics" /usr/bin/python3 -B -u probe31.py \
  "/work/kernels/$e" "/work/kernels/$g" 2>&1 | tee "$w/$run.log"
python3 -B "$pv/pmu31.py" "$w/$run.log" "$w/$run.mcu-rep" "${pci##*/}" "$w/$run.json"
