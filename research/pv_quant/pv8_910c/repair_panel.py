"""Add a post-request score to the 64-item repair timing study only."""

from pathlib import Path

import repair_live as study
from run import digest


def once(code, key, new):
    assert code.count(key) == 1
    return code.replace(key, new)


def main():
    host = once(
        study.TIMING,
        "            from paired_tasks import get_benchmark, long_pair",
        """            from paired_tasks import get_benchmark, long_pair, benchmark_score
            from tokenizers import Tokenizer
            scorer = Tokenizer.from_file("/models/int8/tokenizer.json")""",
    )
    study.TIMING = once(
        host,
        "                        case[arm]=dict(trace=traces",
        """                        judged = benchmark_score(scorer, got, meta["answer"])
                        outcome = [judged["correct"], judged["choice"] is not None,
                                   judged["response_tokens"]]
                        case[arm]=dict(outcome=outcome,trace=traces""",
    )
    old = study.change

    def checked(m, stage, args, cfg, options):
        old(m, stage, args, cfg, options)
        spec = cfg["repair"]
        assert spec["indices"] == list(range(64)) and spec["reps"] == 1
        spec["scoring"] = digest(Path(__file__))
        spec["scorer"] = digest(stage / "paired_tasks.py")
        m.save(stage / "pv_config.json", cfg)

    study.change = checked
    study.main()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    main()
