"""Optional static V calibration. Only applied to paired diagnostic arms, never C8 proper.

A source and result folder is created by live.py per run. The stored V
table is loaded once on each rank and copied into the pre-existing BF16
cache-scale storage at calibration. Keep K's original per-layer calibration.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys

import live
import mixed_depth
from prepare_v_scale import DEVELOPMENT, REQUEST
from run import digest

OVERLAY = "bf916d0ac735159cd7b7eea72611a06d5bd68f2dd753e945f69e99fde459b34b"
SCALES = "56eac415dd221d665099288ee6fb8470f3730179a314a6596df83fb7f31222ce"

REGISTRY = """
_VALUE_STUDY = {}
def value_study(rank):
    from hashlib import sha256
    import json
    def sig(x):
        return sha256(x.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
    data = Path("/mid-ab/dev_scale.json").read_bytes()
    assert sha256(data).hexdigest() == "56eac415dd221d665099288ee6fb8470f3730179a314a6596df83fb7f31222ce"
    table = json.loads(data)["rows"][rank]
    assert list(sorted(_VALUE_STUDY)) == list(range(48))
    responses = []
    for l in range(48):
        state, changed, old, sk = _VALUE_STUDY[l]
        key, value = state.scales
        assert state.calibrated and state.value_trial == (rank,l)
        assert sk == sig(key) and sig(value) == table[l]["quantized"]
        assert state.layer._c8_v_aq_scale.data_ptr() == value.data_ptr()
        assert state.layer._c8_k_aq_scale.data_ptr() == key.data_ptr()
        responses.append([l, sk, old, table[l]["quantized"], changed])
    return dict(rank=rank, layers=responses)
"""

START = """
            import json
            rank, layer_id = self.value_trial
            assert int(self.layer.layer_name.split(".")[2]) == layer_id
            dev_scale_rows = json.loads(Path("/mid-ab/dev_scale.json").read_bytes())["rows"][rank]
            new = torch.tensor(dev_scale_rows[layer_id]["values"], dtype=torch.bfloat16, device="cpu")
            key, val = self.scales
            def sig(x):
                return sha256(x.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
            assert val.shape == new.shape == (2,128) and val.dtype == new.dtype
            assert torch.isfinite(new).all() and (new > 0).all()
            assert sig(new) == dev_scale_rows[layer_id]["quantized"]
            assert layer_id not in _VALUE_STUDY
            _VALUE_STUDY[layer_id] = (self, int((val.cpu() != new).sum()), sig(val), sig(key))
            val.copy_(new)
            assert torch.equal(val.cpu(), new)
            assert table.shape == (PREFILL_PAGES,) and table.is_contiguous()
"""

GET = """
    def flagos_value_study(self):
        import c8_vllm_overlay
        return c8_vllm_overlay.value_study(self.rank)
"""

REPORT = """
    def check_value_trial():
        states = sorted(get_workers(engine,"flagos_value_study"), key=lambda z:z["rank"])
        assert [x["rank"] for x in states] == [0,1]
        assert all(len(x["layers"])==48 for x in states)
        return states
    report['value_at_start'] = check_value_trial()
    report['value_diagnostic_only'] = True
"""


def apply(m, stage, args, cfg, src):
    if digest(src) != SCALES:
        raise ValueError("Not the approved development calibration")
    details = json.loads(src.read_bytes())
    assert details["capture"] == DEVELOPMENT and details["request"] == REQUEST
    assert details["policy"] == "dev_value_per_channel_only"
    assert cfg["depth_policy"] == mixed_depth.plan() and cfg["no_expand"]
    assert cfg["benchmark"] and not cfg["capture"] and not args.rounds and args.natural
    overlay = stage / "c8_vllm_overlay.py"
    bench = stage / "bench_c8_vllm_32k.py"
    assert digest(overlay) == OVERLAY
    m.replace_once(overlay, "class Cache:", REGISTRY + "\nclass Cache:")
    m.replace_once(overlay, "            self.states[index] = state",
                   "            state.value_trial = (self.rank, index)\n            self.states[index] = state")
    m.replace_once(overlay, "            self.calibrated = True", START + "\n            self.calibrated = True")
    first = "    report['pv_shadow'] = validate('shadow')"
    m.replace_once(bench, first, first + REPORT)
    last = "        print('PV_SHADOW_DONE',flush=True)"
    m.replace_once(bench, last, """        report["value_at_end"] = check_value_trial()
        assert report["value_at_end"] == report["value_at_start"]
        write(output,report)
""" + last)
    for f in (overlay, bench):
        compile(f.read_text(), str(f), "exec")
    shutil.copyfile(src, stage / "dev_scale.json")
    cfg["v_calibration"] = dict(
        sha=SCALES, protocol=details["policy"], capture=DEVELOPMENT, request=REQUEST,
        source=digest(Path(__file__)), overlay=digest(overlay), bench=digest(bench),
    )
    m.save(stage / "pv_config.json", cfg)


def main():
    if len(sys.argv) < 5 or sys.argv[2] != "primary":
        raise SystemExit("value_live.py DEV_SCALE primary THREE SIX --mid ... --natural --longbench ...")
    src = Path(sys.argv.pop(1)).resolve(strict=True)
    live.METHODS += GET
    previous = mixed_depth.patch_live

    def patch(m, stage, args, cfg, short):
        previous(m, stage, args, cfg, short)
        apply(m, stage, args, cfg, src)

    mixed_depth.patch_live = patch
    mixed_depth.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep assertions enabled")
    main()
