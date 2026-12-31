#!/usr/bin/env bash
# Run only in the caller's private directory. Per-comparison board selection.
set -euo pipefail
umask 077
usage() {
    cat >&2 <<'HELP'
bash owner.sh init | check | orbit | build | build-tiles
bash owner.sh {audit|pair|pipes|memory} NEW_PREFIX [complete recipe options]
bash owner.sh panels NEW_PREFIX FIRST_PANEL SECOND_PANEL [complete recipe options]
Select P and BOARD before running on the device. R defaults to the private replay.
Set R only to reuse an already verified Orbit result. W is the kit directory.
With no options the recipe is front16 + tileskeep + pairs. An explicit option
list replaces the recipe. Use a fresh prefix for every measurement.
HELP
}
W=$(dirname "$(realpath -e "${BASH_SOURCE[0]}")")
export W PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
cd "$W"
op=${1:-help}
if (($#)); then shift; fi
case "$op" in
    help|-h|--help) usage; exit 0 ;;
    init|check|orbit|build|build-tiles) (($#==0)) || { usage;exit 2; } ;;
    audit|pair|pipes|memory|panels)
        if ! [[ "${1:-}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then usage;exit 2;fi
        prefix=$1
        shift
        ;;
    *) usage;exit 2 ;;
esac
if [[ "$op" == init ]]; then
    python3 -B owner_check.py init
    mkdir live
    tar -xzmf moe-live.tgz -C live
    python3 -B owner_check.py installed
    exit
fi
python3 -B owner_check.py installed
if [[ "$op" == check ]]; then exit;fi
: "${P:?set P to the existing Orbit policy directory}"
: "${BOARD:?select one free physical board before using the kit}"
P=$(realpath -e "$P")
[[ -s "$P/prepare_bound_timing.path" && "$BOARD" =~ ^[0-7]$ ]] || {
    echo "check P and BOARD" >&2; exit 2
}
export BOARD P
if [[ "$op" == orbit ]]; then
    export R="$W/replay"
    mkdir "$R"
    tar -xzmf orbit-reproduce.tgz -C "$R"
    bash "$R/runner/replay.sh" reproduce 2>&1 | tee "$R/run.log"
    test -s "$R/paired.json"
    test -s "$R/graph68.json"
    exit
fi
unset SRC MOE_SEED_CACHE MOE_DOWN_ROOT MOE_MIXED_DOWN
if [[ -e "$W/replay" && -n "${R:-}" && "$(realpath -m "$R")" != "$W/replay" ]]; then
    echo "This directory already has replay/. Unset the inherited R or unpack to a fresh directory." >&2
    exit 2
fi
export R="${R:-$W/replay}" BUILD="$W/live-build" MOE_NZ_LAYOUT=nz-bulk MOE_PULL_COLS=512
source "$W/live/study_env.sh"
if [[ "$op" == build ]]; then
    [[ ! -e "$BUILD" && ! -L "$BUILD" ]] || {
        echo 'existing build; use a fresh unpacked kit' >&2;exit 2
    }
    MOE_BUILD_READ=1 MOE_BUILD_PLANE=1 bash "$M/build_direct.sh"
    bash "$M/build_tiled.sh" tileskeep
    exit
fi
cmp "$M/sources.json" "$BUILD/direct/sources.json"
if [[ "$op" == build-tiles ]]; then
    [[ ! -e "$BUILD/tiles" && ! -L "$BUILD/tiles" ]] || exit 2
    bash "$M/build_tiled.sh" tiles
    exit
fi
source "$M/select_release.sh"
if [[ "$op" == panels ]]; then
    (($#>=2)) || { usage;exit 2; }
    first=$(realpath -e "$1")
    second=$(realpath -e "$2")
    shift 2
fi
if (($#==0)); then
    set -- --plane-reuse front16 --layout tileskeep --blocked-vector pairs
fi
moe_select_release "$@"
printf 'RECIPE'
printf ' %q' "$@"
printf '\n'
if [[ "$op" == panels ]]; then
    : "${ASSETS:?set ASSETS to the local evaluation bundle}"
    bash "$M/release_panels.sh" "$W/$prefix" "$first" "$second" --with-211 "$@"
    exit
fi
case "$op" in
    audit) opts=(--mode audit --warmups 1) ;;
    pair) opts=(--mode pair --warmups 2 --rounds 24 --natural 8) ;;
    pipes) opts=(--mode trace --warmups 1 --metrics PipeUtilization) ;;
    memory) opts=(--mode trace --warmups 1 --metrics Memory) ;;
esac
bash "$W/observe.sh" "$W/$prefix" "${opts[@]}" --candidate route16 "${MOE_RELEASE[@]}"
