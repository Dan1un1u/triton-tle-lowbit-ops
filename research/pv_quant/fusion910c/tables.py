"""In-place C8 KV installation, adapted from b78ae80 pv8_910c/static_calibration.py."""
import json
import shutil
from hashlib import sha256

KEY = "a2cf0c9d9412bc332bffd49e032f70e9e2c39d9aed3a69310ae1db83ba91b18a"
VALUE = "56eac415dd221d665099288ee6fb8470f3730179a314a6596df83fb7f31222ce"
CHECKPOINT = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"
REQUEST = "4f1c0f5efdb95ad57c0fd54b853bf18b025d175384b81ef742b921714bb4511f"
CAPTURE = "e1cfcec05f90a2eafb81c0156ae49d33ccaeef66d4fc77e423a6072613a653dd"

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
""".replace("__KEY__", KEY).replace("__VALUE__", VALUE)


INSTALL = """
    def fixed_tables(command):
        states=sorted(engine.collective_rpc('flagos_fixed_kv',timeout=90,args=(command,)),
                      key=lambda x:x["rank"])
        assert [s["rank"] for s in states]==[0,1] and all(len(s["checks"])==48 for s in states)
        return states
    report["kv_install"] = fixed_tables("install")
"""


def check_files(root):
    files = (root / "keyScale1/dev_k.json", root / "vcal1/dev_scale.json")
    for src, pin in zip(files, (KEY, VALUE)):
        raw = src.read_bytes()
        if sha256(raw).hexdigest() != pin:
            raise ValueError(f"Wrong KV table: {src.name}")
        rec = json.loads(raw)
        assert (rec["request"], rec["capture"], rec["checkpoint"]) == (REQUEST, CAPTURE, CHECKPOINT)
    return files


def install(m, stage, bench, root, timing):
    for src, name in zip(check_files(root), ("key_scale.json", "dev_scale.json")):
        shutil.copyfile(src, stage / name)
    invoke = '    checked = run(candidate, "rope-real-reference", True)'
    m.replace_once(bench, invoke, INSTALL + invoke)
    end = '    report["completed"] = True' if timing else "        print('PV_SHADOW_DONE',flush=True)"
    spaces = " " * (4 if timing else 8)
    extra = ['report["kv_after"] = fixed_tables("check")',
             'assert report["kv_after"] == report["kv_install"]',
             'write(output,report)']
    m.replace_once(bench, end, "".join(spaces + line + "\n" for line in extra) + end)
    return dict(scales=[KEY, VALUE], input_hash=REQUEST, checkpoint=CHECKPOINT)
