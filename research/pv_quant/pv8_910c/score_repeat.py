"""Second scoring pass only. Reverse the order, retain graph and binary checks."""

import sys

import live


def main():
    if "--longbench" not in sys.argv or "--natural" not in sys.argv:
        raise SystemExit("Use with --longbench BLOCK --natural")
    if not __debug__:
        raise RuntimeError("Enable assertions")
    # Keep the frozen calibration, initial shadow, graph and per-call dispatch
    # checks intact. The primary run already audited all 288 tensors per item.
    # Repeat only the two free generation calls, in the opposite order.
    task = live.TASK_PHASE
    old = "offset=(index//4+index+suite)%2"
    assert task.count(old) == 1
    task = task.replace(old, "offset=1-(index//4+index+suite)%2")
    start = task.index("                if long_rows is not None:\n")
    end = task.index('                report["tasks"].append(case)', start)
    task = task[:start] + '                case["repeat_reversed"]=True\n' + task[end:]
    assert "validate(name)" in task and "calls==[127,127]" in task
    assert "pv-shadow-task" not in task
    live.TASK_PHASE = task
    live.main()


if __name__ == "__main__":
    main()
