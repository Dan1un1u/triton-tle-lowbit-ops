: "${P800_DEVICE:?Set P800_DEVICE to the selected /dev/xpu node}"
: "${P800_UUID:?Set P800_UUID to the UUID reported for that card by xpu-smi -L}"
test -c "$P800_DEVICE"
test -c /dev/xpuctrl
uuid=$P800_UUID
card=$(xpu-smi -L | awk -v uuid="$uuid" '$1=="XPU" && index($0,uuid) {print $2+0}')
[[ "$card" =~ ^[0-9]+$ ]]
xpu-smi | awk -v card="$card" '$2==card && $3=="P800" {
    print; getline; print; idle=($0 ~ /[[:space:]]0MiB[[:space:]]*\//)
} END{exit !idle}'
