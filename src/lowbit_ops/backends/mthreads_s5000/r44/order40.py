"""Probe MP31's paired production/consumption window without moving releases.

diag* experiments deliberately change arithmetic. They only run through
probe_flow.py --diagnostic, and seal.paths rejects them for model traffic.
"""
from generate import replace


def order(s,flag):
    a=s.index("    auto advance =")
    b=s.index("    int tile = first_tile + 1;",a)
    body=s[a:b]
    assert "pipeline_v.consumer_wait" not in body and "pipe_k_read" in body
    load=body.index("      auto column_scales =")
    qk=body.index("      mute::gemm(tiled_mma_qk")
    pv=body.index("      mute::gemm(tiled_mma_pv")
    wait=body.index("      mate::warpsquad_wait<1>();")
    if flag in ("issueq","issueboth"):
        raise ValueError("Scale reads between outstanding TCE groups withdrawn after an asynchronous device error")
    if flag in ("issueinv","issuezero"):
        k=body[qk:pv]
        v=body[pv:wait]
        c=body[load:qk]
        seq={"issueinv":v+k+c,"issuezero":c+k+v}
        body=body[:load]+seq[flag]+body[wait:]
        if flag in ("issueinv","issuezero"):
            body=replace(body,"mate::warpsquad_wait<1>();","mate::warpsquad_wait<0>();")
    elif flag in ("diagtwoq","diagtwov","diagthreev"):
        j=qk if flag=="diagtwoq" else pv
        gemm=body[j:body.index(";",j)+1]
        body=body[:j]+(gemm+"\n")*(2 if flag=="diagthreev" else 1)+body[j:]
    elif flag=="diagpack":
        for i in (0,1):
            s=replace(s,f"auto b{i}=__musa_f2e4m3_rn_bst4(x{i});",
                      f"unsigned b{i}=__float_as_uint(x{i}[0]) & 0x3f3f3f3fu;")
        return s
    else:
        raise ValueError(flag)
    return s[:a]+body+s[b:]
