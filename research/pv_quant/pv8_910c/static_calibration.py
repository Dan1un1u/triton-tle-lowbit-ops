"""Install both independent KV scale tables once in a private C8 benchmark.

There is no per-request table selection and no write to a permanent overlay.
The original calibration, RoPE reference, graph verification and mixed-PV
dispatch checks are left in place. Frozen and candidate see the same tables.
"""

import json
from pathlib import Path
import shutil
import sys

import key_live
import live
import mixed_depth
import value_live
from run import digest


WORKER = """
    def flagos_fixed_kv(self, command):
        import torch
        import json
        from hashlib import sha256
        from pathlib import Path
        def sig(t):
            return sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        def read_table(file, commit, collection, field):
            src = Path("/mid-ab",file).read_bytes()
            assert sha256(src).hexdigest()==commit
            records = json.loads(src)[collection][self.rank]
            table = torch.tensor([z["values"] for z in records],device="cpu",dtype=torch.bfloat16)
            assert table.shape == (48,2,128)
            assert torch.isfinite(table).all() and (table>0).all()
            assert all(sig(v)==z[field] for v,z in zip(table,records,strict=True))
            return table
        assert command in ("install","check")
        torch.npu.synchronize()
        states = self.flagos_c8.states
        assert sorted(states)==list(range(48))
        if command=="install":
            assert not hasattr(self,"_pv8_fixed_addresses")
            keys=read_table("key_scale.json","__KEY__","ranks","scale")
            values=read_table("dev_scale.json","__VALUE__","rows","quantized")
            self._pv8_fixed_addresses = []
            self._pv8_fixed_digests = [
                [sig(k),sig(v)] for k,v in zip(keys,values,strict=True)
            ]
        rec = []
        for lid in range(48):
            state = states[lid]
            assert state.calibrated and state.page_size == 512
            k,v = state.scales
            assert k.shape==v.shape==(2,128) and k.dtype==v.dtype==torch.bfloat16
            ids=(k.data_ptr(),v.data_ptr())
            assert ids==(state.layer._c8_k_aq_scale.data_ptr(),state.layer._c8_v_aq_scale.data_ptr())
            if command=="install":
                self._pv8_fixed_addresses.append(ids)
                k.copy_(keys[lid])
                v.copy_(values[lid])
            assert ids==self._pv8_fixed_addresses[lid]
            sums=[sig(k.cpu()),sig(v.cpu())]
            assert sums==self._pv8_fixed_digests[lid]
            rec.append(sums)
        stack=[sig(torch.stack([states[i].scales[j] for i in range(48)]).cpu()) for j in (0,1)]
        return dict(rank=self.rank,tables=stack,checks=rec)
""".replace("__KEY__", key_live.SCALES).replace("__VALUE__", value_live.SCALES)


INSTALL = """
    def fixed_tables(command):
        states=sorted(engine.collective_rpc('flagos_fixed_kv',timeout=90,args=(command,)),
                      key=lambda x:x["rank"])
        assert [s["rank"] for s in states]==[0,1] and all(len(s["checks"])==48 for s in states)
        return states
    report["kv_install"] = fixed_tables("install")
"""


def apply(m, stage, args, cfg, key, value):
    assert digest(key) == key_live.SCALES and digest(value) == value_live.SCALES
    kd, vd = json.loads(key.read_bytes()), json.loads(value.read_bytes())
    assert kd["capture"] == vd["capture"] == key_live.DEVELOPMENT
    assert kd["request"] == vd["request"] == key_live.REQUEST
    assert kd["checkpoint"] == vd["checkpoint"]
    assert cfg["depth_policy"] == mixed_depth.plan() and cfg["no_expand"]
    assert digest(stage / "c8_vllm_overlay.py") == value_live.OVERLAY
    assert not cfg.get("tasks") and not args.teacher
    assert args.natural == bool(args.capture)
    assert args.rounds == (0 if args.natural else 16)
    if args.natural:
        assert args.raw and args.float_qk and args.all_q
    shutil.copyfile(key, stage / "key_scale.json")
    shutil.copyfile(value, stage / "dev_scale.json")
    bench = stage / "bench_c8_vllm_32k.py"
    invoke = '    checked = run(candidate, "rope-real-reference", True)'
    m.replace_once(bench, invoke, INSTALL + invoke)
    end = ('        print(\'PV_SHADOW_DONE\',flush=True)' if args.natural
           else '    report["completed"] = True')
    prefix = " " * (8 if args.natural else 4)
    extra = [
        'report["kv_after"] = fixed_tables("check")',
        'assert report["kv_after"] == report["kv_install"]',
        'write(output,report)',
    ]
    m.replace_once(bench, end, "".join(prefix + s + "\n" for s in extra) + end)
    compile(bench.read_text(), str(bench), "exec")
    cfg["fixed_kv"] = dict(
        scales=[key_live.SCALES,value_live.SCALES],
        source=digest(Path(__file__)), host=digest(bench),
        input_hash=kd["request"], checkpoint=kd["checkpoint"],
    )
    m.save(stage / "pv_config.json", cfg)


def main():
    key, value = [Path(sys.argv.pop(1)).resolve(strict=True) for i in range(2)]
    assert sys.argv[1] == "primary"
    live.METHODS += WORKER
    old = mixed_depth.patch_live

    def hook(m, stage, args, cfg, short):
        old(m, stage, args, cfg, short)
        apply(m, stage, args, cfg, key, value)

    mixed_depth.patch_live = hook
    mixed_depth.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable all checks")
    main()
