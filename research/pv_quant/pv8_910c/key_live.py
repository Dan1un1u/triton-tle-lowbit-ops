"""In-engine crossover of K calibration for the *same* mixed PV kernel.

The existing activation-scale buffer is modified between independent
requests, after all preceding work is synchronized. V never changes.
Use only for a fresh 32K experiment in a private copy of the C8 runtime.
"""

import json
import shutil
import sys
from pathlib import Path

import live
import mixed_depth
from prepare_k_scale import DEVELOPMENT, REQUEST, SCHEME
from run import digest
from value_live import OVERLAY

SCALES = "a2cf0c9d9412bc332bffd49e032f70e9e2c39d9aed3a69310ae1db83ba91b18a"

METHOD = """
    def flagos_crossover_key(self, mode):
        from hashlib import sha256
        import torch
        import json
        from pathlib import Path
        def sig(x):
            return sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

        assert mode in ("stock_k","dev_k")
        torch.npu.synchronize()
        states = self.flagos_c8.states
        assert sorted(states)==list(range(48))
        slots=[states[l] for l in range(48)]
        assert all(s.calibrated and s.page_size==512 for s in slots)
        def snapshot(index):
            return torch.stack([s.scales[index] for s in slots]).cpu()
        def pointers():
            pairs = []
            for s in slots:
                k,v=s.scales
                assert s.layer._c8_k_aq_scale.data_ptr()==k.data_ptr()
                assert s.layer._c8_v_aq_scale.data_ptr()==v.data_ptr()
                pairs.append((k.data_ptr(),v.data_ptr()))
            return pairs
        if not hasattr(self,'trial_key_data'):
            raw=Path('/mid-ab/key_scale.json').read_bytes()
            assert sha256(raw).hexdigest() == "__K_HASH__"
            spec=json.loads(raw)["ranks"][self.rank]
            source=snapshot(0)
            vref=snapshot(1)
            dev=torch.tensor([t["values"] for t in spec],device="cpu",dtype=torch.bfloat16)
            assert dev.dtype==source.dtype==vref.dtype
            assert dev.shape==source.shape==vref.shape==(48,2,128)
            assert torch.isfinite(dev).all() and (dev>0).all()
            assert torch.isfinite(source).all() and (source>0).all()
            assert all(sig(t)==s['scale'] for t,s in zip(dev,spec,strict=True))
            assert not dev.equal(source)
            delta=float((dev.float()-source.float()).norm()/source.float().norm())
            self.trial_key_data=(source,dev,vref,pointers(),delta)
        source,dev,vref,ptrs,delta=self.trial_key_data
        assert ptrs==pointers()
        want=source if mode=="stock_k" else dev
        for state,scale in zip(slots,want,strict=True):
            state.scales[0].copy_(scale)
        now=snapshot(0)
        assert now.equal(want) and vref.equal(snapshot(1)) and ptrs==pointers()
        return dict(rank=self.rank,mode=mode,layers=48,k=sig(now),v=sig(vref),
                    change=int((dev!=source).sum()),relative=delta)
""".replace("__K_HASH__", SCALES)

BEFORE = """
            def set_key(name):
                q=engine.collective_rpc("flagos_crossover_key",timeout=90,args=(name,))
                q=sorted(q,key=lambda t:t["rank"])
                assert [v["rank"] for v in q]==[0,1] and all(v["mode"]==name for v in q)
                if name not in report["tables"]:
                    report["tables"][name]=q
                assert q==report["tables"][name]
                return [v["k"] for v in q]
            report['tables']={}
            report['key_study']=True
            set_key("stock_k")
            set_key("dev_k")
            for a,b in zip(report['tables']['stock_k'],report['tables']['dev_k'],strict=True):
                assert a["k"]!=b["k"] and a["v"]==b["v"]
"""


def tasks(template):
    def one(a, b):
        nonlocal template
        assert template.count(a) == 1, a
        template = template.replace(a, b)

    one('            report["tasks"]=[]', BEFORE + '            report["tasks"]=[]')
    one('order=["frozen","int8"]', 'order=["stock_k","dev_k"]')
    one(
        '                    label=f"pv-{name}-task-{index}"',
        '                    scales=set_key(name)\n                    label=f"pv-int8-{name}-task-{index}"',
    )
    one('enable(engine,"flagos_select_pv",name)', 'enable(engine,"flagos_select_pv","int8")')
    one("workers=validate(name)", 'workers=validate("int8")')
    one("case[name]=dict(**metrics_task,", "case[name]=dict(**metrics_task,table=scales,")
    one(
        '                    label=f"pv-shadow-task-{index}"',
        '                    case["check_table"]=set_key("dev_k")\n                    label=f"pv-shadow-task-{index}"',
    )
    one(
        'case["frozen"]["correct"],case["int8"]["correct"]',
        'case["stock_k"]["correct"],case["dev_k"]["correct"]',
    )
    return template + '            set_key("stock_k")\n'


def patch(m, stage, args, cfg, src):
    assert digest(src) == SCALES and digest(stage / "c8_vllm_overlay.py") == OVERLAY
    data = json.loads(src.read_bytes())
    assert (
        data["capture"] == DEVELOPMENT and data["request"] == REQUEST and data["policy"] == SCHEME
    )
    assert (
        cfg["depth_policy"] == mixed_depth.plan() and cfg["no_expand"] and cfg["task_count"] == 64
    )
    assert not args.rounds and cfg["natural"] and not cfg["capture"] and not args.teacher
    assert cfg["benchmark"]["file"] in ("block00.json", "block07.json")
    shutil.copyfile(src, stage / "key_scale.json")
    cfg["key_diagnostic"] = {
        "source": digest(Path(__file__)),
        "input_hash": REQUEST,
        "scale": SCALES,
        "runner": digest(stage / "bench_c8_vllm_32k.py"),
        "calibration": data["policy"],
    }
    m.save(stage / "pv_config.json", cfg)


def main():
    src = Path(sys.argv.pop(1)).resolve(strict=True)
    assert sys.argv[1] == "primary"
    live.METHODS += METHOD
    live.TASK_PHASE = tasks(live.TASK_PHASE)
    old = mixed_depth.patch_live

    def hook(m, stage, args, cfg, short):
        old(m, stage, args, cfg, short)
        patch(m, stage, args, cfg, src)

    mixed_depth.patch_live = hook
    mixed_depth.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
