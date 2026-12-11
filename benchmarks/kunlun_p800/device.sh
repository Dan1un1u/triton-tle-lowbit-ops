: "${P800_DEVICE:?Set P800_DEVICE to the selected /dev/xpu node}"
: "${P800_UUID:?Set P800_UUID to the UUID reported for that card by xpu-smi -L}"
test -c "$P800_DEVICE"
test -c /dev/xpuctrl
uuid=$P800_UUID
node=$(basename -- "$(realpath -e -- "$P800_DEVICE")")
pci=$(basename -- "$(realpath -e -- "/sys/class/kunlun/$node/device")")
if ! xpu-smi | awk -v pci="$pci" '
    $3 == "P800" && tolower(substr($7, length($7)-length(pci)+1)) == tolower(pci) {
        print
        if (getline) {
            print
            idle = ($0 ~ /[[:space:]]0MiB[[:space:]]*\//)
        }
    }
    END {exit !idle}
'; then
    printf 'Selected P800 device %s (%s) is busy or unavailable.\n' "$P800_DEVICE" "$pci" >&2
    exit 1
fi
