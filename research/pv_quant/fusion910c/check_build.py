"""Optional no-device smoke compile for the pinned Ascend 910_9382 image."""
from triton.compiler import ASTSource, compile as triton_compile
from triton.backends.compiler import GPUTarget

import offset_runtime


def generate(kernel, dtypes, values):
    names = kernel.arg_names
    assert len(names)==len(dtypes)+len(values)
    signature = {k:v for k,v in zip(names,dtypes+["constexpr"]*len(values))}
    constants = {n:v for n,v in zip(names[len(dtypes):],values)}
    attrs = {(i,):[["tt.divisibility",16]] for i in range(len(dtypes))}
    inp = ASTSource(kernel,signature,constants,attrs)
    result = triton_compile(inp,target=GPUTarget("npu","Ascend910_9382",0),
                            options={"num_warps":4,"multibuffer":False})
    print(kernel.__name__,values,len(result.asm["npubin"]),flush=True)


if __name__=="__main__":
    # CPU-only check. This image queries the driver even for an explicit
    # compilation target. Supply that same SoC name within this process only.
    # Results are discarded. The NPU runs use the stock device compiler.
    from triton.backends.ascend.driver import NPUUtils
    NPUUtils.get_arch = lambda self: "Ascend910_9382"
    for bias in (True,False):
        generate(offset_runtime._residual,["*i8","*fp16","*i8","*i32","*fp16"],[0,bias])
    generate(offset_runtime._parts,["*i8","*i32"],[])
    generate(offset_runtime._finish,["*i32","*bf16","*fp16","*bf16","*fp32"],[])

    import transpose_runtime
    for swap in (True,False):
        generate(transpose_runtime._prepare_v,["*i8","*i8","*i32","*fp16"],[0,swap])
