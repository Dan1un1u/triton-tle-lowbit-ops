import torch
import triton
import triton.language as tl
from triton.experimental import tle
import compact_normalize_payload

@triton.jit
def normalize(Source,Mass,Target,Group:tl.constexpr,Rows:tl.constexpr,Inverse:tl.constexpr):
    tle.raw.call(compact_normalize_payload.compact_normalize_raw,
                 (Source,Mass,Target,tl.program_id(0),tl.full((),Group,tl.int32),
                  tl.full((),Rows,tl.int32),tl.full((),int(Inverse),tl.int32)))


def normalize_uncorrected_rows(source, mass, target):
    rows=source.size(0)
    group_rows=2048
    assert source.shape==(rows,128) and mass.numel()==rows and target.shape==source.shape
    assert rows % 8 == 0
    normalize[(triton.cdiv(rows,group_rows),)](
        source,mass,target.view(torch.int32),group_rows,rows,False,enable_fp_fusion=False)
