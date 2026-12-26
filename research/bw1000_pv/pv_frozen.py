"""Reference custom W8A8 with unchanged prefill dispatch, sampler observation only."""

import argparse
import json

from pv_common import BASE, NaturalAudit, add_evaluation, install, measure

if __name__ == "pv_frozen":
    from bw1000_decode_load_worker import Audit as BaseAudit

    class Audit(NaturalAudit, BaseAudit):
        pass


def main():
    from vllm import LLM

    p = argparse.ArgumentParser()
    add_evaluation(p)
    args = p.parse_args()
    options = dict(
        json.loads((BASE / "w8a8.json").read_bytes())["options"],
        worker_cls="bw1000_decode_load_worker.Worker",
        worker_extension_cls="pv_frozen.Audit",
    )
    engine = LLM(**options)
    report = install(engine, True, args.natural)
    report.update(arm="frozen", options=options)
    measure(engine, report, args)


if __name__ == "__main__":
    main()
