"""Run several diagnosed comparisons on a single idle GPU without reloading MUSA."""
import gc
import shlex
import sys
import trial
import variants
import trace_loop


def run(jobs):
    for job in jobs:
        args = shlex.split(job)
        assert args[0] in ("trial","trace_loop","variants")
        sys.argv = args
        {"trial":trial,"trace_loop":trace_loop,"variants":variants}[args[0]].main()
        gc.collect()


if __name__=="__main__":
    run(sys.argv[1:])
