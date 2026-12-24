#!/usr/bin/env bash
# Run on the 910C host after prepare.py; P is the existing read-only Orbit template directory.
set -euo pipefail
umask 077
: "${P:?set Orbit evidence directory}" "${BOARD:?choose a free board}" "${R:?set private prepare.py output parent}"
I=$(dirname "$(realpath "$0")")
F="$R/src/research/pv_quant/fusion910c"
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE C8_PVRW_WORK
mode=${1:-reproduce}
if [[ $mode == bound ]]; then mode=reproduce; fi
[[ "$BOARD" =~ ^[0-7]$ ]] || { echo "Invalid physical board" >&2; exit 2; }
ORBIT_TEMPLATE_BOARD=$(cut -d: -f1 "$P/board")
export ORBIT_TEMPLATE_BOARD
python3 "$I/orbit_board.py" "$BOARD"
if [[ $mode == develop ]]; then
    cp -r "$I/candidate" "$F/candidate"
fi
cp "$I/orbit_board.py" "$F/"
if [[ ! -e $F/zw_schedule.py ]]; then
    cp "$I/zw_schedule.py" "$F/"
    python3 "$F/zw_schedule.py"
fi
cmp "$I/zw_schedule.py" "$F/zw_schedule.py"
base=r7+den+center+native+prefix
screen() {
    local n=$1 tag=$2 rounds=$3 candidate=$4
    shift 4
    local log="$R/$tag.log"
    if [[ -e $log ]]; then echo "Already attempted $tag. Choose a new R." >&2; exit 1; fi
    python3 "$F/screen.py" "$(cat "$P/b$n.path")" "$@" --board "$BOARD" \
        --rounds "$rounds" --ready --export --edge-pack "$P/edge" \
        --wide-source "$(cat "$P/b16384.path")" | tee "$log"
    panel=$(dirname "$(awk '/^RESULT / {print $2}' "$log")")
    python3 "$I/summary.py" graph "$panel/report.json" "$candidate" > "$R/$tag.json"
    for rank in 0 1; do
        docker run --rm --runtime=runc --pull=never --network none --cpus=6 \
            -e TORCH_DEVICE_BACKEND_AUTOLOAD=0 -e OPENBLAS_NUM_THREADS=1 -e OMP_NUM_THREADS=6 \
            -e PYTHONPATH=/src/fusion910c:/src/protected910c -v "${F%/*}:/src:ro" \
            -v "$I/check_torch.py:/check.py:ro" -v "${panel}:/proof:ro" \
            --entrypoint /usr/bin/nice sha256:30420ed54a8846e18309d73d09fd14e7319660d12660a576689999cae0c0c95a \
            -n 12 python3 -B /check.py /proof "$rank" "$candidate" | tee "$R/$tag-r$rank.json"
    done
}
case "$mode" in
    ablation)
        for n in 32768 24576 16384; do
            u=wide+$base
            if [[ $n == 16384 ]]; then u=$base; fi
            screen "$n" "graph$n" 90 var3 "$u" "$u+zwboth" "$u+zwtrim" "$u+zwall"
        done
        ;;
    reproduce|develop)
        if [[ $mode == reproduce ]]; then
            screen 32768 graph68 96 var1 "wide+$base+stock68" "wide+$base+zw68"
        else
            screen 32768 graph68 96 var1 "wide+$base+zw68" "wide+$base+workspace"
        fi
        root=$(python3 "$I/paired.py" "$(cat "$P/prepare_bound_timing.path")" "$panel" "$BOARD" "$mode" "$R")
        echo "$root" > "$R/paired.path"
        model="$root/c8-decode-host-compat-v2"
        bash "$model/w8a8-input/run.sh" "$root"
        python3 "$I/summary.py" paired "$model/w8a8/paired/c8-result.json" > "$R/paired.json"
        ;;
    *) echo "Choose reproduce, develop or ablation" >&2; exit 2 ;;
esac
