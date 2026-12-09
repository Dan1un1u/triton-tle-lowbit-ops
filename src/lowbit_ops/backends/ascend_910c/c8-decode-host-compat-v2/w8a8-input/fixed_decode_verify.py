"""Keep the model graph and regular sampling while replaying one observed output."""

from pathlib import Path
import json

from e2e_bench_common import OUTPUT_TOKENS, token_hash, write
from fixed_decode_tokens import FixedDecodeTokens


TRAJECTORY = Path("/fixed-trajectory/trajectory.json")


class FixedRequestWorker:
    def flagos_install_fixed_decode(self, tokens):
        runner = self.model_runner
        assert not hasattr(self, "flagos_fixed_request")
        self.flagos_fixed_request = FixedDecodeTokens(runner, tokens)
        runner._sample = self.flagos_fixed_request
        return self.rank

    def flagos_begin_fixed_decode(self):
        self.flagos_fixed_request.begin()
        return self.rank

    def flagos_finish_fixed_decode(self):
        return dict(rank=self.rank, replaced=self.flagos_fixed_request.finish())


def save_trajectory(output, request_config):
    ids = list(output)
    assert len(ids) == OUTPUT_TOKENS
    assert not TRAJECTORY.exists()
    write(TRAJECTORY, dict(tokens=ids, sha256=token_hash(ids),
                           input_sha256=request_config["input_token_sha256"]))


class FixedRequestReplay:
    def __init__(self, engine, request_config):
        self.engine = engine
        data = json.loads(TRAJECTORY.read_text())
        self.tokens = tuple(data["tokens"])
        self.sha256 = token_hash(self.tokens)
        assert self.sha256 == data["sha256"] and len(self.tokens) == OUTPUT_TOKENS
        assert request_config["input_token_sha256"] == data["input_sha256"]
        ranks = engine.collective_rpc("flagos_install_fixed_decode", timeout=60, args=(list(self.tokens),))
        assert sorted(ranks) == [0, 1]

    def call(self, callback):
        ranks = self.engine.collective_rpc("flagos_begin_fixed_decode", timeout=60)
        assert sorted(ranks) == [0, 1]
        try:
            row, generated = callback()
        finally:
            workers = self.engine.collective_rpc("flagos_finish_fixed_decode", timeout=60)
        assert sorted(item["rank"] for item in workers) == [0, 1]
        counts = {item["replaced"] for item in workers}
        assert OUTPUT_TOKENS in counts and counts <= {0, OUTPUT_TOKENS}
        assert tuple(generated) == self.tokens and row["output_token_sha256"] == self.sha256
        row["fixed_decode_workers"] = workers
        return row, generated
