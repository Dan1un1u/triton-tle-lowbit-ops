"""Compile each shape independently before spending shared device time."""
from check_build import generate
from triton.backends.ascend.driver import NPUUtils
import residual_pack

if __name__=="__main__":
    NPUUtils.get_arch=lambda self:"Ascend910_9382"
    for tile in (16,32,64,128):
        for clamp in (True,False):
            try:
                generate(residual_pack._blocks, ["*i8","*fp16","*i8","*fp16"],[0,tile,clamp])
            except Exception as e:
                print("REJECT",tile,clamp,type(e).__name__,str(e)[:150],flush=True)
