"""Isolate greedy generation from the original BF16 timing run on the same board."""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from longbench import check, deploy
from run import FROZEN, REPORTS, digest, replace

CONTROL = "c8-decode-host-reference-v1"
PINS = {
    "bench_fixed_decode_bf16.py": "e0c53b216a0ee5b0c6aa4f6559fcfd8de808e7bd9cb42f1f12cfa5f255f42ffd",
    "e2e_bench_common.py": "3a2170adaadc02c741ff52331ec617359376c59f86e2bbac3dd4bf20ec971f4c",
    "run.sh": "1d362644dd989d4b2f566c3cec5c097d4d40915d0fde1b9b08632471dda01c35",
}
CONTROL_CODE = """
    from recall import input_rows, score
    from e2e_bench_common import token_hash
    report = dict(completed=False, setup=config, physical_devices=DIES, retrieval=[],
                  diagnostic="Natural greedy BF16 control. No token injection. Not a latency run.")
    for i in range(2):
        request(engine, ids, sampler, arm, f"warm-{i}")
    for case,tok,(prompt,gold,locations) in input_rows([(FIRST,COUNT)]):
        assert len(prompt)==32768
        row,generated = request(engine, prompt, sampler, arm, f"recall-{case}")
        assert token_hash(generated)==row["output_token_sha256"]
        result = {"case": case, "input_token_sha256":token_hash(prompt),
                  "bf16":dict(score(tok,generated,gold,locations),output_token_sha256=token_hash(generated))}
        report["retrieval"].append(result)
        print("RECALL",case,result["bf16"]["correct"],flush=True)
        write(output,report)
    assert len(report["retrieval"])==COUNT
    report["completed"]=True
    write(output,report)
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--board", type=int, choices=range(8), required=True)
    parser.add_argument("--recall", type=int, nargs=2, metavar=("START", "COUNT"))
    parser.add_argument(
        "--private", action="store_true", help="Board-local research queue"
    )
    parser.add_argument("--longbench", type=Path, help="Prepared 32K task directory")
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Run the pinned 12 fixed and 6 natural BF16 requests, without evaluation prompts.",
    )
    parser.add_argument(
        "--continuation",
        type=Path,
        help="Measure NLL of the actual document continuation",
    )
    parser.add_argument(
        "--choice-probe",
        action="store_true",
        help="Format diagnostic only. Requires --longbench.",
    )
    parser.add_argument(
        "--reserve-table",
        action="store_true",
        help="Run the complete, independent 216-case retrieval control.",
    )
    args = parser.parse_args()
    if args.reserve_table and (
        args.recall != [0, 216] or args.timing or args.longbench or args.continuation
    ):
        parser.error("Use --reserve-table with --recall 0 216")
    if args.choice_probe and not args.longbench:
        parser.error("--choice-probe requires --longbench DIR")
    if args.continuation and args.longbench:
        parser.error("Choose one scoring protocol")
    if args.timing and (args.recall or args.longbench or args.continuation):
        parser.error("Timing and downstream checks must run separately.")
    total = len(check(args.longbench)) if args.longbench else 216
    if args.continuation:
        import continuation

        total = len(continuation.check(args.continuation))
    if args.recall is None:
        args.recall = [0, total]
    first, count = args.recall
    if first < 0 or count <= 0 or first + count > total:
        parser.error(f"Expected a non-empty subset of [0,{total})")
    owner = FROZEN / CONTROL / "bf16-input"
    for key, expected in PINS.items():
        if digest(owner / key) != expected:
            raise ValueError(f"BF16 reference changed: {key}")
    root = Path(tempfile.mkdtemp(prefix="quant-attention-resume-bfrec-", dir=REPORTS))
    print("WORK", root, flush=True)
    for d in ("tle-e2e-decode-profile-input", "cann-moe-decode-prefix-vllm-input"):
        (root / d).symlink_to(FROZEN / d, target_is_directory=True)
    stage = root / CONTROL / "bf16-input"
    shutil.copytree(owner, stage)
    worker = stage / "bench_fixed_decode_bf16.py"
    dies = [2 * args.board, 2 * args.board + 1]
    if args.timing:
        # The pinned BF16 "after" run loads the same reference continuation
        # as the C8 pair. The copied trajectory is mounted read-only.
        import json

        trajectory = FROZEN / CONTROL / "trajectory" / "trajectory.json"
        paired = FROZEN / "c8-decode-host-compat-v2" / "trajectory" / trajectory.name
        assert json.loads(trajectory.read_bytes()) == json.loads(paired.read_bytes())
        (stage.parent / "trajectory").mkdir()
        shutil.copyfile(trajectory, stage.parent / "trajectory" / trajectory.name)
        replace(worker, "physical_devices=[2, 3]", f"physical_devices={dies}")
    else:
        (stage.parent / "trajectory").mkdir()
        original = worker.read_text()
        if args.continuation:
            continuation.stage_files(stage, args.continuation)
            assert original.count("    pass") == 1
            original = original.replace("    pass", continuation.METHODS)
            code = continuation.BF16_PHASE
        else:
            deploy(stage, args.longbench, reserve=args.reserve_table)
            code = CONTROL_CODE
            if args.choice_probe:
                import choice_probe

                choice_probe.deploy(stage)
                assert original.count("    pass") == 1
                original = original.replace("    pass", choice_probe.METHODS)
                code = choice_probe.bf_phase(code)
        body = (
            code.replace("DIES", str(dies))
            .replace("FIRST", str(first))
            .replace("COUNT", str(count))
        )
        if args.longbench:
            body = body.replace(
                "Natural greedy BF16 control",
                "LongBench v2 32K subset. Natural greedy BF16 control",
            )
        worker.write_text(
            original[: original.index('    if phase == "before":')]
            + body
            + original[original.index("if __name__") :]
        )
    compile(worker.read_text(), str(worker), "exec")
    launcher = stage / "run.sh"
    if args.private:
        replace(
            launcher,
            "logs/ascend-baselines.lock",
            f"logs/pv-private-board-{args.board}.lock",
        )
    replace(launcher, "proc-mem -i 1 ", f"proc-mem -i {args.board} ")
    replace(
        launcher,
        "ASCEND_VISIBLE_DEVICES=2,3 ",
        f"ASCEND_VISIBLE_DEVICES={dies[0]},{dies[1]} ",
    )
    replace(launcher, "flock -w 1600 9", "flock -w 5400 9")
    replace(launcher, "20s 1800s docker run", "20s 3600s docker run")
    env = dict(os.environ, FLAGOS_FIXED_PHASE="after", FLAGOS_FIXED_ACCESS="ro")
    subprocess.run(["bash", str(launcher), str(root)], check=True, env=env)
    print("RESULT", root / CONTROL / "bf16-after/default/bf16.json", flush=True)


if __name__ == "__main__":
    main()
