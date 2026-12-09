"""Replay an observed token trajectory outside the captured model graph."""

import torch


class FixedDecodeTokens:
    def __init__(self, runner, tokens):
        assert len(tokens) == 128 and all(isinstance(token, int) and token >= 0 for token in tokens)
        self.original = runner._sample
        self.tokens = {
            dtype: torch.tensor(tokens, dtype=dtype, device=runner.device).view(-1, 1, 1)
            for dtype in (torch.int32, torch.int64)
        }
        self.length = len(tokens)
        self.active = False
        self.index = 0

    def begin(self):
        assert not self.active
        self.index = 0
        self.active = True

    def finish(self):
        assert self.active
        self.active = False
        return self.index

    def __call__(self, logits, spec_decode_metadata):
        result = self.original(logits, spec_decode_metadata)
        if self.active:
            assert spec_decode_metadata is None and result.logprobs_tensors is None
            sampled = result.sampled_token_ids
            assert sampled.shape == (1, 1) and self.index < self.length
            # Only switch the tensor descriptor. Sampling and graph replay
            # still run normally, with no additional device copy per token.
            result.sampled_token_ids = self.tokens[sampled.dtype][self.index]
            self.index += 1
        return result
