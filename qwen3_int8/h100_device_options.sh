#!/usr/bin/env bash

h100_device_options() {
    local gpu=$1 library src
    H100_CUDA_UUID=$(nvidia-smi -i "$gpu" --query-gpu=uuid --format=csv,noheader)
    H100_DRIVER=$(nvidia-smi -i "$gpu" --query-gpu=driver_version --format=csv,noheader)
    H100_DEVICES=(--device "/dev/nvidia$gpu" --device /dev/nvidiactl --device /dev/nvidia-uvm)
    if [[ -c /dev/nvidia-uvm-tools ]]; then H100_DEVICES+=(--device /dev/nvidia-uvm-tools); fi
    for library in libcuda.so.1 libnvidia-ml.so.1 libnvidia-ptxjitcompiler.so.1 \
        libnvidia-gpucomp.so."$H100_DRIVER" libnvidia-nvvm.so."$H100_DRIVER"; do
        src=$(ldconfig -p | awk -v candidate="$library" '$1 == candidate && /x86-64/ && !found++ {print $NF}')
        if [[ -n "$src" && -f "$src" ]]; then
            H100_DEVICES+=(-v "$(readlink -f "$src"):/run/flagos/nvidia/$library:ro")
        elif [[ "$library" == libcuda.so.1 ]]; then
            printf 'H100_HOST_LIBCUDA_MISSING\n' >&2
            return 24
        fi
    done
}
