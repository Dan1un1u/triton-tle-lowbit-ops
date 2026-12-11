# The original image is shared by the official and custom replays.
P800_IMAGE=${P800_IMAGE:-sha256:76c73fdeaa3451631d1d29036f257d08130e78f1910de4106909d720499c5e09}
: "${P800_FLAGTREE_DIR:?Set P800_FLAGTREE_DIR to the team XPU3 overlay}"
p800_runtime_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

p800_verify_environment() {
    local image_id
    image_id=$(docker image inspect --format '{{.Id}}' "$P800_IMAGE")
    python3 "$p800_runtime_dir/verify_environment.py" --image-id "$image_id" \
        --flagtree-dir "$P800_FLAGTREE_DIR" "$@"
    P800_IMAGE=$image_id
}
