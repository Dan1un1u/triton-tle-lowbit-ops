"""Stable ordering of expert column tasks using the existing route extents."""
import triton
import triton.language as tl
from triton.experimental import tle

import gate_job_plan_payload as payload

@triton.jit
def order_jobs(prefix,destination,CLUSTERS:tl.constexpr):
    tle.raw.call(payload.gate_job_plan,(prefix,destination,tl.full((),CLUSTERS,tl.int32)))
