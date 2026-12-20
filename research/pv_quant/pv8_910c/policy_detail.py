"""Record CPU-only error diagnostics before the unchanged C8 verification assertions."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import policy_comparison

SUPPLEMENT = """
def pv_gate_detail(codes, scales, ref_codes, ref_scales):
    assert all(x.device.type=="cpu" for x in (codes,scales,ref_codes,ref_scales))
    assert codes.shape==ref_codes.shape and scales.numel()==ref_scales.numel()==len(codes)
    v=codes.float()
    w=ref_codes.float()
    a=scales.float().reshape(-1,1)
    b=ref_scales.float().reshape(-1,1)
    def rows(v):
        return v.double().square().sum(1)
    # v*a - w*b == (v-w)*b + v*(a-b). These squared norms need not be additive.
    diff=(v-w).abs()
    return torch.stack((rows(w*b),rows(v*a-w*b),rows((v-w)*b),rows(v*(a-b)),
                        (diff==1).sum(1).double(),(diff>1).sum(1).double(),
                        diff.max(1).values.double(),(a!=b).double().flatten()),dim=1)

def pv_gate_print(rank,layer,kind,values):
    import json
    t=torch.cat(values)
    n=len(t)
    full=t.sum(0)
    assert full[0]>0
    ratio=lambda x: float((full[x]/full[0])**0.5)
    ng=n//12
    grouped=t[:ng*12,:2].reshape(ng,12,2).sum(1)
    support=grouped[:,0]>0
    group=(grouped[support,1]/grouped[support,0]).sqrt()
    stats=dict(rank=rank,layer=layer,kind=kind,rows=n,l2=ratio(1),codes_at_ref_scale=ratio(2),
               scale_at_device_codes=ratio(3),one=int(full[4]),more=int(full[5]),max_code=int(t[:,6].max()),
               rows_changed_scale=int(full[7]),total_error=float(full[1]),total_ref=float(full[0]),
               highest_row_share=float(t[:,1].max()/full[1].clamp_min(1e-40)),
               groups=len(group),over=int((group>=.01).sum()),partial_rows=n-12*ng,
               p99=float(group.kthvalue(max(1,(99*len(group)+99)//100)).values),worst=float(group.max()))
    print("PV_CPU_RESIDUAL",json.dumps(stats,sort_keys=True,allow_nan=False,separators=(",",":")),flush=True)
"""


def add_detail(m, stage):
    path = stage / "gate_half_vllm_overlay.py"
    original = path.read_text()
    ref = sha256(path.read_bytes()).hexdigest()
    m.replace_once(
        path,
        "        matches = 0\n        assert tuple(codes.shape)",
        "        matches = 0\n        row_detail = []\n        assert tuple(codes.shape)",
    )
    m.replace_once(
        path,
        "            matches += (actual_codes == ref_codes).sum().item()",
        """            matches += (actual_codes == ref_codes).sum().item()
            row_detail.append(pv_gate_detail(actual_codes,actual_scale,ref_codes,ref_scale))
        pv_gate_print(self.rank,layer,"full_silu",row_detail)""",
    )
    m.replace_once(
        path,
        '            print("PV_GATE_CHECK",',
        """            pv_gate_print(self.rank,layer,"sample_fixpipe",[pv_gate_detail(quant,out_scale,code,sc)])
            print("PV_GATE_CHECK",""",
    )
    with path.open("a", encoding="utf8") as f:
        f.write(SUPPLEMENT)
    code = path.read_text()
    assert code.count("assert ") >= original.count("assert ")
    assert all(line in code for line in original.splitlines() if "assert " in line)
    compile(code, str(path), "exec")
    return ref, sha256(path.read_bytes()).hexdigest()


def main():
    original = policy_comparison.edits

    def edits(m, stage):
        original(m, stage)
        before, after = add_detail(m, stage)
        print(
            "PV_GATE_PROOF",
            json.dumps(
                {
                    "before": before,
                    "after": after,
                    "driver": sha256(Path(__file__).read_bytes()).hexdigest(),
                }
            ),
            flush=True,
        )

    policy_comparison.edits = edits
    policy_comparison.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertion checks")
    main()
