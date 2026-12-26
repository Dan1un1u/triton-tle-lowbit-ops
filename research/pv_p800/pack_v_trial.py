"""Diagnostic microbenchmark only. Read S8 V from the first 100 KiB of
a selected 200 KiB slot. The selector cannot depend on the consuming Q tile.
The alternative arm uses the original pointers and keeps the K640 symbol.
Compressed operands are created before the timed interval, never in vLLM.
"""
import argparse
from pathlib import Path


def generate(staged):
    stem="p800_history_640_depth3.xpu"
    code=(staged/stem).read_text()
    conf=(staged/"p800_pv_config.hpp").read_text()
    assert "#define PV_LOCAL 0\n" in conf and "#define PV_GROUPED 0\n" in conf
    pipeline=(staged/"p800_pv_pipeline.hpp").read_text()
    original="""        lock(load_engine);
        __builtin_xpu_dma_cfg(4,1,bits(v_gain),0);
        __builtin_xpu_dma_cfg(1,0,0,1);
        __builtin_xpu_dma_cfg(0,src>>32,0,2);
        __builtin_xpu_dma_cfg(v_sram,src,pv_width*2,3);
        __builtin_xpu_dma_cfg(pv_width,pv_width*2,live,4);
        __builtin_xpu3_dma_run(0);
        unlock(load_engine);"""
    assert pipeline.count(original)==1
    replacement="        dma_rect(load_engine,v_sram,src,pv_width,live,4);"
    pipeline=pipeline.replace(original,replacement)
    assert code.count('#include "p800_pv_pipeline.hpp"')==2
    (staged/"p800_pack_v_trial.xpu").write_text(
        code.replace('#include "p800_pv_pipeline.hpp"',pipeline))


def pack(value,ctrl,ctx,layer):
    import torch
    from pv_features import intervals
    assert value.dtype==torch.float16 and value.shape[0]==4 and value.shape[2]==160
    assert value.is_contiguous() and value.size(1)>=ctx
    shadow=value.cpu().clone()
    changes=0
    cw=ctrl.cpu().tolist()
    for head,(start,n) in enumerate(intervals(layer,ctx)):
        if n==0:
            continue
        g=cw[4+head]
        assert 1<=g<=127 and int(g)==g
        assert 640*(start+n)<=ctx-8192
        slabs=shadow[head,start*640:(start+n)*640].reshape(n,640,160)
        assert (slabs[:,:,128]==1).all()
        restored=slabs.float()
        restored[:,:,129:]=0.
        assert torch.isfinite(restored).all()
        codes=(restored*g).round().clamp(-128,127).to(torch.int8)
        assert (codes[:,:,128]==int(g)).all()
        # The first half of each slot is a contiguous signed byte tile.
        dest=slabs.view(torch.int8).reshape(n,2,-1)
        dest[:,0].copy_(codes.reshape(n,-1))
        dest[:,1].fill_(-87)
        changes+=n
    return shadow.to(value.device),changes


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",type=Path)
    generate(p.parse_args().stage)
