from pathlib import Path
import json
import torch
import triton
from aiter import silu_and_mul
from backends.hygon_bw1000.swiglu import swiglu_768
from bench_five import DEVICE,paired,validate
from row_layout_probe import _swiglu_roc_rcp
source=torch.load("/work/pipeline-swiglu-layer47.pt",map_location="cpu",weights_only=True)
x=(source if torch.is_tensor(source) else source["gate_up"]).to(DEVICE,dtype=torch.float16).contiguous()
assert x.shape==(65536,1536)
g,u=x.float().chunk(2,dim=-1)
expected=((g*u)*torch.reciprocal(1.0+torch.exp(-g))).half()
del g,u,source
base,control,ours=(torch.empty_like(expected) for _ in range(3))
def vendor():
 silu_and_mul(base,x)
 return base
def selected():
 _swiglu_roc_rcp[(65536//8*6,)](x,control,8,128,True,num_warps=2,enable_fp_fusion=False)
 return control
def candidate():
 return swiglu_768(x,row_tile=8,num_warps=2,quantize=False,out=ours)
assert torch.cuda.device_count()==1 and triton.runtime.driver.active.get_current_target().arch=="gfx936"
samples,results=paired({"fp16":vendor,"selected":selected,"candidate":candidate},burst=8,rounds=9)
samples["l2"]=validate("SwiGLU backend entry",results["candidate"],expected)
samples["elements"]=expected.numel()
samples["speedup"]=samples["median_us"]["fp16"]/samples["median_us"]["candidate"]
Path("/work/swiglu-entry-verified.json").write_text(json.dumps(samples,indent=2)+"\n")
print("SWIGLU_ENTRY",samples["median_us"],samples["speedup"],samples["l2"])
