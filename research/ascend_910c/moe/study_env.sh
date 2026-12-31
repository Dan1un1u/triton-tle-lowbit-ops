#!/usr/bin/env bash
# Source in Bash inside a private experiment directory. No server-wide settings.
: "${P:?Orbit policy directory}" "${R:?verified reproduce directory}" "${BOARD:?free physical board number}"
: "${BUILD:?fresh path for this build}"
M=$(dirname "$(realpath -e "${BASH_SOURCE[0]}")")
P=$(realpath -e "$P")
R=$(realpath -e "$R")
BUILD=$(realpath -m "$BUILD")
test -s "$P/prepare_bound_timing.path" && test -s "$R/paired.json" && test -s "$R/graph68.json" || {
    echo 'Need successful Orbit reproduce and a bound policy directory' >&2
    return 1
}
A="$R/src/research/pv_quant/fusion910c"
B=$(dirname "$(realpath -e "$(cat "$P/prepare_bound_timing.path")")")
J=$(dirname "$(dirname "$B")")
HF="$J/profile-32k-prefill-down-fp16-handoff-build-v1"
test -s "$M/sources.json" && test -s "$B/pv_config.json" && test -s "$HF/half-fixpipe.bc" || {
    echo 'Missing a packaged overlay, vLLM template or C8 Down input' >&2
    return 1
}
export P R M B J A HF BOARD BUILD
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
# Preserve a separate reference graph and the original attention binary.
# Override before sourcing this file for an isolated four-slice experiment.
# Leave unset to reproduce the two archived natural cohorts.
PREFILL=(--prefix match --mixed-down "${MOE_DOWN_ROOT:-$BUILD/mixed}" --parts 4 --norm-epilogue packed)
GRAPH=(--pick pair --act --gate --down stripe160 --router vweave)
RECIPE=(--objects "$BUILD/objects" "${PREFILL[@]}" "${GRAPH[@]}")
# Current prefill variant. RECIPE remains the control for the ab85 isolation.
MOE_CURRENT=("${RECIPE[@]}" --vector skew256)

# L1 reuse and token-wise coefficients. Keep this independent of MOE_DOWN_ROOT.
MOE_NEXT=(--objects "$BUILD/next/objects" --prefix match --mixed-down "$BUILD/next/mixed"
          --parts 4 --norm-epilogue packed "${GRAPH[@]}" --vector skew256 --fold tokens)

# Optional experiments. Keep the control and each modification individually
# selectable. The selected layout and pull width must match build_direct.sh.
MOE_NZ_LAYOUT=${MOE_NZ_LAYOUT:-nz-bulk}
MOE_PULL_COLS=${MOE_PULL_COLS:-512}
case "$MOE_NZ_LAYOUT" in nz-bulk|nz-strided) ;; *) echo 'unknown NZ layout' >&2; return 2;; esac
case "$MOE_PULL_COLS" in 128|256|512) ;; *) echo 'invalid Decode pull width' >&2; return 2;; esac
export MOE_NZ_LAYOUT MOE_PULL_COLS
MOE_NZ_ROOT="$BUILD/direct/$MOE_NZ_LAYOUT"
MOE_LINK_ROOT="$BUILD/direct/link"
MOE_DIRECT=(--objects "$BUILD/next/objects" --prefix match --mixed-down "$MOE_NZ_ROOT" --parts 4
            --norm-epilogue packed "${GRAPH[@]}" --vector skew256 --fold tokens)
MOE_PULL=(--decode-link "$MOE_LINK_ROOT" --link-lanes 2 --link-pull-width "$MOE_PULL_COLS")
MOE_COMBINED=("${MOE_DIRECT[@]}" "${MOE_PULL[@]}")
MOE_COHORT=(--nz-root "$MOE_NZ_ROOT" --decode-link "$MOE_LINK_ROOT" --link-pull-width "$MOE_PULL_COLS")

# 217 experiment only. Select --down-policy and an optional --parent-policy.
MOE_POLICIES=(--objects "$BUILD/next/objects" --prefix match --mixed-down "$BUILD/schedules" --parts 4
              --norm-epilogue packed "${GRAPH[@]}" --vector skew256 --fold tokens "${MOE_PULL[@]}")
