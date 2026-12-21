"""A held-out two-table control on the preselected HotpotQA block 11 only."""

import json
import shutil
import sys
from pathlib import Path

import key_live
import live
import mixed_depth
import value_live
from run import digest

BLOCK = 11
LABELS = ("stock_kv", "dev_kv")
METHOD = """
    def flagos_crossover_key(self, mode):
        import json
        from hashlib import sha256
        from pathlib import Path
        import torch
        def sig(x):
            return sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        assert mode in ("stock_kv", "dev_kv")
        torch.npu.synchronize()
        states = self.flagos_c8.states
        assert sorted(states) == list(range(48))
        slots = [states[l] for l in range(48)]
        assert all(s.calibrated and s.page_size == 512 for s in slots)
        def ptrs():
            pairs = []
            for s in slots:
                k,v=s.scales
                assert s.layer._c8_k_aq_scale.data_ptr() == k.data_ptr()
                assert s.layer._c8_v_aq_scale.data_ptr() == v.data_ptr()
                pairs.append((k.data_ptr(),v.data_ptr()))
            return pairs
        def snapshot():
            return tuple(torch.stack([s.scales[i] for s in slots]).cpu() for i in (0,1))
        if not hasattr(self,"trial_both_data"):
            source = snapshot()
            units = (
                ("key_scale.json", "__KEY_HASH__", "ranks", "scale"),
                ("dev_scale.json", "__VAL_HASH__", "rows", "quantized"),
            )
            dest = []
            delta = []
            for x, (name, checksum, field, fp) in zip(source,units,strict=True):
                raw = (Path("/mid-ab")/name).read_bytes()
                assert sha256(raw).hexdigest() == checksum
                spec = json.loads(raw)[field][self.rank]
                y = torch.tensor([e["values"] for e in spec],device="cpu",dtype=torch.bfloat16)
                assert y.dtype == x.dtype and x.shape == y.shape == (48,2,128)
                assert all(torch.isfinite(t).all() and (t>0).all() for t in (x,y))
                assert all(sig(t) == el[fp] for t,el in zip(y,spec,strict=True))
                assert not y.equal(x)
                dest.append(y)
                delta.append([int((x!=y).sum()),float((y.float()-x.float()).norm()/x.float().norm())])
            self.trial_both_data = (source,tuple(dest),ptrs(),delta)
        source, dest, origin, delta = self.trial_both_data
        assert origin == ptrs()
        want = source if mode == "stock_kv" else dest
        for j,s in enumerate(slots):
            for i in (0,1):
                s.scales[i].copy_(want[i][j])
        now=snapshot()
        assert origin == ptrs() and all(x.equal(y) for x,y in zip(want,now,strict=True))
        return dict(rank=self.rank,mode=mode,layers=48,k=sig(now[0]),v=sig(now[1]),delta=delta)
""".replace("__KEY_HASH__", key_live.SCALES).replace("__VAL_HASH__", value_live.SCALES)


def tasks(template):
    text = key_live.tasks(template)
    old = 'assert a["k"]!=b["k"] and a["v"]==b["v"]'
    check = 'assert a["k"]!=b["k"] and a["v"]!=b["v"]'
    old_ids = 'return [v["k"] for v in q]'
    new_ids = 'return [[v["k"],v["v"]] for v in q]'
    assert text.count(old) == text.count(old_ids) == 1
    new = text.replace(old, check).replace(old_ids, new_ids)
    for a, b in (("stock_k", LABELS[0]), ("dev_k", LABELS[1]), ("key_study", "joint_study")):
        assert a in new and b not in new
        new = new.replace(a, b)
    return new


def patch(m, stage, args, cfg, first, second):
    assert digest(first) == key_live.SCALES and digest(second) == value_live.SCALES
    assert digest(stage / "c8_vllm_overlay.py") == value_live.OVERLAY
    k = json.loads(first.read_bytes())
    v = json.loads(second.read_bytes())
    assert k["capture"] == v["capture"] == key_live.DEVELOPMENT
    assert k["request"] == v["request"] == key_live.REQUEST
    assert k["checkpoint"] == v["checkpoint"]
    assert cfg["depth_policy"] == mixed_depth.plan() and cfg["no_expand"]
    assert cfg["task_count"] == 64 and cfg["benchmark"]["file"] == f"block{BLOCK:02}.json"
    assert not args.rounds and not cfg["capture"] and cfg["natural"] and not args.teacher
    shutil.copyfile(first, stage / "key_scale.json")
    shutil.copyfile(second, stage / "dev_scale.json")
    cfg["joint_diagnostic"] = {
        "source": digest(Path(__file__)),
        "template": digest(Path(key_live.__file__)),
        "input_hash": k["request"],
        "scales": [key_live.SCALES, value_live.SCALES],
        "runner": digest(stage / "bench_c8_vllm_32k.py"),
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    first, second = [Path(sys.argv.pop(1)).resolve(strict=True) for _ in range(2)]
    assert sys.argv[1] == "primary"
    live.METHODS += METHOD
    live.TASK_PHASE = tasks(live.TASK_PHASE)
    old = mixed_depth.patch_live

    def hook(m, stage, args, cfg, short):
        old(m, stage, args, cfg, short)
        patch(m, stage, args, cfg, first, second)

    mixed_depth.patch_live = hook
    mixed_depth.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
