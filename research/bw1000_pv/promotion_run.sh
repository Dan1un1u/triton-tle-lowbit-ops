#!/usr/bin/env bash
# Run from the research branch with two *disposable*, detached worktrees.
set -euo pipefail
umask 077
: "${RUN:?private parent with src241 and src296}" "${GPU:?idle render node}" "${CASES:?confirmation inputs}" "${PANEL:?series 2 directory}"
cd "$(realpath "$RUN")"
run=$PWD
p=research/bw1000_pv
rev=bb1be271d6321ded5dea8f1c070b77fc6a4bc05d
prev=652887c44721f42bae6c3a1a6519ffb09a879b01
test -c "$GPU"
test "$(git -C src296 rev-parse HEAD)" = "$rev"
test "$(git -C src241 rev-parse HEAD)" = "$prev"
for c in 241 296; do
    ! git -C "src$c" symbolic-ref -q HEAD || exit 1
done
seal=9d610d04404ba7a449f2ff57717f5b8e46b0f5222c5079bab4da1b5ba04940ff
test "$(sha256sum "$PANEL/panel.json" | cut -d' ' -f1)" = "$seal"
python3 -B "src296/$p/unseen.py" verify "$PANEL"
common=(--gpu "$GPU" --cases "$CASES" --arm panel --gate pack4_kn --page flip8
        --matched-controls --rank-gate 87 --o-rows)
s296() {
    python3 -B "src296/$p/next_run.py" --root "$run/s296" "${common[@]}" \
        --policy guard43 --qkv-layout dpp16 "$@"
}
s241() {
    python3 -B "src241/$p/next_run.py" --root "$run/s241" "${common[@]}" \
        --qkv-layout q32_vec2_rcp --sites 1215/all/0 1213/all/1,42 \
        1246/all/2,4,6-7,9-15,17-19,21,24-27,29-31,34-39,41,44-47 \
        1184/8192/22 1246/16384,24576,32768/22 1184/8192,16384/23,33 \
        1246/24576,32768/23,33 1184/16384/43 1246/8192/43 1215/24576,32768/43 "$@"
}
bridge=(--epilogues hidden router tail)
extra=(--panel "$PANEL" --holdout-subdir)
case "${1:-}" in
  prepare)
    for c in 296 241; do
        python3 -B "src296/$p/checkout_receipt.py" "src$c" "$(git -C "src$c" rev-parse HEAD)" > "receipt$c.json"
    done
    # Adapt only the evaluation panel ID and its expected digest on the old checkout.
    python3 -B - "$seal" <<'PY'
import hashlib, json, sys
from pathlib import Path
f=Path("src241/research/bw1000_pv/unseen.py")
old=f.read_bytes()
new=old
for a,b in [(b"bw-followup-distinct-v1",b"bw-followup-distinct-v2"),
            (b"cdf4662754c99efdafd625a482d14d761639f321faee75f209e289cda1482417",sys.argv[1].encode())]:
    assert old.count(a)==1
    new=new.replace(a,b)
assert [line.split(b" = ")[0] for line,y in zip(old.splitlines(),new.splitlines()) if line!=y]==[b"PROTOCOL",b"SEAL"]
f.write_bytes(new)
Path("panel-adapter.json").write_text(json.dumps({k:hashlib.sha256(data).hexdigest()
    for k,data in [("before",old),("after",new)]},indent=2)+"\n")
PY
    python3 -B "src241/$p/unseen.py" verify "$PANEL"
    printf '%s\n' "$GPU" > gpu
    s296 --steps prepare tail-probe fixed
    s296 "${bridge[@]}" --steps bridge-shadow bridge-fixed bridge-live
    s241 --steps prepare fixed
    ;;
  natural)
    test "$(cat gpu)" = "$GPU"
    test -s s296/live-check/livecheck.json
    test -s s241/fixed/requests.json
    s296 "${extra[@]}" "${bridge[@]}" --steps bridge-natural
    s241 "${extra[@]}" --steps candidate
    s296 "${extra[@]}" --steps v1119 frozen native bf16
    ;;
  *) echo 'Use prepare first. Check live replay and both builds, then natural.' >&2; exit 2;;
esac
