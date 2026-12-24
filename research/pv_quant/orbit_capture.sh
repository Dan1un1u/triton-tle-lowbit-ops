#!/usr/bin/env bash
# Each diagnostic request stores the projection before the frozen dynamic quantizer.
set -euo pipefail
mkdir raw
cp *.sh *.py raw/
cd raw
python3 - <<'PY'
from pathlib import Path
p=Path("capture.sh")
s=p.read_text()
pos='file.write_text(text)'
assert s.count(pos)==1
s=s.replace(pos,'''hook='        _count("kv_write", key.size(0))'
assert text.count(hook)==1
text=text.replace(hook,hook+"\\n        if value.shape[0] == 8192:\\n            self._pv_raw = (key.detach().clone(), value.detach().clone())")
text=text.replace("self.scale,output[:n])","self.scale,output[:n],projected=(*self._pv_raw,query[:n]))")
file.write_text(text)''')
p.write_text(s)
p=Path("capture_pv.py")
s=p.read_text().replace('live_arm=None):','live_arm=None, projected=None):').replace('        "context": context,','        "projected": projected[1].cpu(),\n        "raw_k": projected[0].cpu(),\n        "raw_q": projected[2].cpu(),\n        "context": context,')
p.write_text(s)
PY
for kind in "$@"; do
    bash replay_online.sh capture "$kind" > "$kind.log" 2>&1 || { tail -12 "$kind.log";exit 1; }
    awk '/^DATA_DIR=/' "$kind.log"
done
