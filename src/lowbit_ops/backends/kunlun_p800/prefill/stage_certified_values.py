import triton
import triton.language as tl
from triton.experimental import tle
import stage_certified_v_payload

@triton.jit
def stage_v(source,history,causal,ACTIVE:tl.constexpr,PADDED:tl.constexpr,START:tl.constexpr,
            TILE:tl.constexpr):
    tle.raw.call(stage_certified_v_payload.stage_certified_v_tle,
                 (source,history,causal,tl.full((),ACTIVE,tl.int32),tl.full((),PADDED,tl.int32),
                  tl.full((),START,tl.int32),tl.program_id(0),tl.full((),TILE,tl.int32)))


def stage_certified_values(source, history, causal, active, padded, start):
    panel_rows = 8
    panels_per_program = 64
    assert active % panel_rows == padded % panel_rows == start % panel_rows == 0
    panels = 4 * padded // panel_rows
    stage_v[(triton.cdiv(panels, panels_per_program),)](
        source, history, causal, active, padded, start, panels_per_program, enable_fp_fusion=False,
    )
