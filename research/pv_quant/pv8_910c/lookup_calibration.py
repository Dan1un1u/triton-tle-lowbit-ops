"""Replay retrieval with the same one-time fixed scales as the static benchmark."""

import json
import shutil
import sys
from pathlib import Path

import static_calibration as install
from run import digest


def apply(m, stage, args, cfg, key, value):
    assert args.natural and not args.rounds and not args.teacher and not cfg["capture"]
    assert cfg["benchmark"]["count"] == cfg["task_count"] == 54
    assert cfg["benchmark"]["file"] in ["block%02d.json" % i for i in range(2, 6)]
    assert cfg["task_sha"] == "31b97f40d0f6961635d6a225a16507f70d1d251bdc747384a0aba4adbca0cc7d"
    assert cfg["depth_policy"] == install.mixed_depth.plan() and cfg["no_expand"]
    assert digest(stage / "c8_vllm_overlay.py") == install.value_live.OVERLAY
    assert digest(key) == install.key_live.SCALES and digest(value) == install.value_live.SCALES
    kd, vd = json.loads(key.read_bytes()), json.loads(value.read_bytes())
    assert kd["capture"] == vd["capture"] == install.key_live.DEVELOPMENT
    assert kd["request"] == vd["request"] == install.key_live.REQUEST
    assert kd["checkpoint"] == vd["checkpoint"]
    for file, name in ((key, "key_scale.json"), (value, "dev_scale.json")):
        shutil.copyfile(file, stage / name)
    host = stage / "bench_c8_vllm_32k.py"
    invoke = '    checked = run(candidate, "rope-real-reference", True)'
    m.replace_once(host, invoke, install.INSTALL + invoke)
    end = "        print('PV_SHADOW_DONE',flush=True)"
    m.replace_once(host, end, """
        report["kv_after"] = fixed_tables("check")
        assert report["kv_after"] == report["kv_install"]
        write(output,report)
""" + end)
    compile(host.read_text(), str(host), "exec")
    cfg["fixed_kv"] = dict(
        scales=[install.key_live.SCALES, install.value_live.SCALES],
        source=digest(Path(install.__file__)), lookup_driver=digest(Path(__file__)),
        host=digest(host), input_hash=kd["request"], checkpoint=kd["checkpoint"],
    )
    m.save(stage / "pv_config.json", cfg)


def main():
    key, value = [Path(sys.argv.pop(1)).resolve(strict=True) for _ in range(2)]
    assert sys.argv[1] == "primary"
    install.live.METHODS += install.WORKER
    old = install.mixed_depth.patch_live

    def hook(m, stage, args, cfg, short):
        old(m, stage, args, cfg, short)
        apply(m, stage, args, cfg, key, value)

    install.mixed_depth.patch_live = hook
    install.mixed_depth.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Keep checks enabled")
    main()
