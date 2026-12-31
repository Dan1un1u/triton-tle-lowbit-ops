#!/usr/bin/env bash
# Source after study_env.sh. Explicit parameters, no changes to the default recipe.
# Use the same selection for fixed trajectory, natural questions and operator replay.
moe_select_release() {
    : "${BUILD:?source study_env.sh}" "${MOE_NZ_ROOT:?source study_env.sh}"
    local layout=row plane=off gate=default vector='' seen=' ' key
    MOE_RELEASE=()
    MOE_NATURAL=()
    MOE_REPLAY=()
    while (( $# )); do
        key=$1
        if (( $# < 2 )) || [[ "$seen" == *" $key "* ]]; then
            echo "duplicate or incomplete release option $key" >&2
            return 2
        fi
        seen+="$key "
        case "$key" in
            --plane-reuse) plane=$2 ;;
            --gate-read) gate=$2 ;;
            --layout) layout=$2 ;;
            --blocked-vector) vector=$2 ;;
            *) echo "unknown release option $key" >&2; return 2 ;;
        esac
        shift 2
    done
    [[ "$plane" =~ ^(off|fill|front8|back8|front16|back16)$ ]] || return 2
    [[ "$gate" =~ ^(default|2|3|4|6)$ ]] || return 2
    [[ "$layout" =~ ^(row|tiles|tileskeep)$ ]] || return 2
    if [[ "$layout" == row ]]; then
        [[ -z "$vector" ]] || { echo "row layout has no blocked producer" >&2; return 2; }
    else
        [[ "$vector" =~ ^(pairs|step|shuffle)$ ]] || {
            echo "choose the blocked producer matching the grouped consumer" >&2; return 2
        }
    fi
    if [[ "$layout" == row && "$gate" == default && "$plane" == off ]]; then
        MOE_RELEASE=("${MOE_COMBINED[@]}")
        MOE_NATURAL=("${MOE_COHORT[@]}")
        return 0
    fi
    [[ "$MOE_NZ_LAYOUT" == nz-bulk ]] || return 2
    local root=$MOE_NZ_ROOT
    local -a extra=()
    if [[ "$layout" != row ]]; then
        root="$BUILD/$layout"
        [[ -s "$root/vector/blocked.o" ]] || { echo "build_tiled.sh $layout required" >&2; return 2; }
        extra+=(--blocked-vector "$vector")
    fi
    if [[ "$plane" != off ]]; then
        if [[ "$plane" != fill && ! -s "$BUILD/next/objects/moe_reclaim.o" ]]; then
            echo "build_direct.sh with MOE_BUILD_PLANE=1 required" >&2
            return 2
        fi
        extra+=(--plane-reuse "$plane")
    fi
    if [[ -n "${extra[*]}" ]]; then MOE_REPLAY=("$root" "${extra[@]}"); fi
    if [[ "$gate" != default ]]; then
        [[ -s "$BUILD/next/objects/moe_read.o" ]] || {
            echo "build_direct.sh with MOE_BUILD_READ=1 required" >&2; return 2
        }
        extra+=(--gate-read "$gate")
    fi
    MOE_RELEASE=(--objects "$BUILD/next/objects" --prefix match --mixed-down "$root" --parts 4
                 --norm-epilogue packed "${GRAPH[@]}" --vector skew256 --fold tokens
                 "${MOE_PULL[@]}" --down-policy late "${extra[@]}")
    MOE_NATURAL=(--nz-root "$root" --decode-link "$MOE_LINK_ROOT" --link-pull-width "$MOE_PULL_COLS"
                 "${extra[@]}")
}
