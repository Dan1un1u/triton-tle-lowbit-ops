from pathlib import Path
from triton.experimental import tle

SOURCE = str(Path(__file__).with_name("gate_job_plan.xpu"))

@tle.raw.dialect("xpu3",file=SOURCE)
def gate_job_plan(prefix,order,clusters):
    ...
