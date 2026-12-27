#!/usr/bin/env bash
# Use a separate, already staged research directory, never a sealed run.
# Tool source in this worktree, inputs mounted read-only by lab.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
folder=$(realpath "$1")
action=$2
label=$3
[[ "$label" =~ ^[A-Za-z0-9_]+$ && ! -e "$folder/$label.json" ]]
[[ -f "$folder/block_times.py" && -f "$folder/boundary.py" ]]
export TRITON_STORE_BINARY_ONLY=0
case $action in
    guard|rect|pages)
        cp "$here"/{decode_live,decode_stride,decode_probe,decode_rect,qk_guard_check}.py "$folder/"
        [[ -f "$folder/shared/quant_attention/decode_active.py" || -f "$folder/decode_active.py" ]]
        if [[ $action == pages ]]; then
            cp "$here/qk_page_check.py" "$folder/"
            args=(qk_page_check.py --out "$label.json")
        elif [[ $action == rect ]]; then
            cp "$here"/{sparse_bridge,sparse_bridge_payload}.py "$folder/"
            python3 -B "$here/build_sparse_bridge.py" "$folder"
            args=(decode_probe.py --output "$label.json" --bridges --strides --words --plans --native-words --rect io)
        else
            args=(qk_guard_check.py --out "$label.json")
        fi
        ;;
    edge)
        cp "$here"/{edge_io,edge_payload,prefix_cost}.py "$folder/"
        python3 -B "$here/build_edge_io.py" "$folder"
        args=(edge_io.py --out "$label.json")
        ;;
    strides)
        cp "$here"/{prefix_flow,prefix_ring,prefix_cost,prefix_stride}.py "$folder/"
        python3 -B "$here/prefix_stride.py" --generate "$folder"
        bash "$here/../../../benchmarks/kunlun_p800/build_native.sh" "$folder" \
            px_stride_{n96,n48,n24,n12,a192,a48,a12}
        args=(prefix_stride.py --output "$label.json")
        ;;
    rings)
        cp "$here"/{prefix_flow,prefix_ring,prefix_cost}.py "$folder/"
        python3 -B "$here/prefix_ring.py" --generate "$folder"
        bash "$here/../../../benchmarks/kunlun_p800/build_native.sh" "$folder" \
            px_ring_{s2p3,s3p2,s3p4,s4p3,s4p4,k3,k4}
        args=(prefix_ring.py --output "$label.json")
        ;;
    static)
        cp "$here"/{static_probe,static_payload,prefix_cost,guard_probe,guard_payload,region_io,region_payload}.py "$folder/"
        python3 -B "$here/build_regions_static.py" "$folder"
        args=(static_probe.py --out "$label.json")
        ;;
    row)
        cp "$here"/{row_cache,row_cache_payload}.py "$folder/"
        python3 -B "$here/build_row_cache.py" "$folder"
        args=(row_cache.py --out "$label.json")
        ;;
    regroup)
        source_dir="$here/../../../src/lowbit_ops/backends/kunlun_p800"
        cp "$here"/{regroup_probe.py,prefix_cost.py} "$folder/"
        cp "$source_dir"/prefill/{regroup_local.py,regroup_payload.py} "$source_dir/native/prefix_regroup.xpu" "$folder/"
        args=(regroup_probe.py --out "$label.json")
        ;;
    map|logical|reshape)
        cp "$here"/{map_probe,prefix_mapping,prefix_cost}.py "$folder/"
        args=(map_probe.py --out "$label.json")
        if [[ "$action" != map ]]; then args+=(--reduction "$action"); fi
        ;;
    risk)
        cp "$here"/{guard_probe,guard_payload,prefix_cost}.py "$folder/"
        python3 -B "$here/guard_work.py" "$folder"
        args=(guard_probe.py --out "$label.json")
        ;;
    regions)
        cp "$here"/{region_io,region_payload,prefix_cost}.py "$folder/"
        python3 -B "$here/build_regions.py" "$folder"
        args=(region_io.py --out "$label.json")
        ;;
    *)
        echo "choose guard, rect, pages, edge, rings, strides, static, row, regroup, map, logical, risk or regions" >&2
        exit 1
        ;;
esac
bash "$here/../lab.sh" run "$folder" "${args[@]}"
