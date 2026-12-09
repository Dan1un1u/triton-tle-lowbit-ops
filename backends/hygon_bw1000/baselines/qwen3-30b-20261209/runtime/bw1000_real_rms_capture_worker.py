"""Capture real Post-Attention RMSNorm arguments for a standalone FP16 replay."""

from pathlib import Path

import torch

from bw1000_decode_load_worker import Audit as PackedKeyAudit, Worker as PackedKeyWorker


LAYERS = (0, 23, 47)
SHAPE = (8192, 2048)
EPSILON = 1.0e-6


def _capture_inputs(module, args, kwargs, *, layer, records, destination):
    value = args[0] if args else kwargs.get("x", kwargs.get("value"))
    residual = args[1] if len(args) > 1 else kwargs.get("residual")
    if not isinstance(value, torch.Tensor) or tuple(value.shape) != SHAPE:
        return
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("Prefill activation capture received a captured graph invocation")
    if not isinstance(residual, torch.Tensor) or tuple(residual.shape) != SHAPE:
        raise RuntimeError("Post-Attention norm requires a matching residual")
    if (value.dtype, residual.dtype) != (torch.bfloat16, torch.bfloat16):
        raise RuntimeError("Expected the actual model's BF16 activation and residual")
    if tuple(module.weight.shape) != (SHAPE[1],) or module.variance_epsilon != EPSILON:
        raise RuntimeError("Model layer changed the expected hidden size or epsilon")
    chunk = len(records)
    if chunk >= 4:
        raise RuntimeError("Too many selected prefill calls during a single request")
    # Capture the input at the standalone boundary after FP32 residual addition.
    # Move argument snapshots off the device before casting to the bench dtype.
    activation = value.detach().cpu().float()
    activation.add_(residual.detach().cpu().float())
    activation = activation.half().contiguous()
    gain = module.weight.detach().cpu().half().contiguous()
    if not torch.isfinite(activation).all() or not torch.isfinite(gain).all():
        raise RuntimeError("The real input is not finite at the FP16 standalone boundary")
    filename = f"layer-{layer:02d}-chunk-{chunk + 1}.pt"
    record = dict(layer=layer, chunk=chunk + 1, shape=list(SHAPE), dtype="float16",
                  value_dtype=str(value.dtype), residual_dtype=str(residual.dtype),
                  source_gain_dtype=str(module.weight.dtype), epsilon=module.variance_epsilon,
                  source="post_attention_layernorm",
                  contract="FP16(FP32(activation)+FP32(residual)) to standalone FP16 RMSNorm",
                  filename=filename)
    torch.save(dict(activation=activation, gain=gain, record=record), destination / filename)
    records.append(record)
    print("BW1000_REAL_RMS_INPUT", layer, chunk + 1, filename, flush=True)


class Worker(PackedKeyWorker):
    pass


class Audit(PackedKeyAudit):
    def begin_post_attention_capture(self, path):
        from vllm.model_executor.models.qwen3_moe import Qwen3MoeDecoderLayer

        layers = {int(name.split(".")[-1]): module
                  for name, module in self.model_runner.model.named_modules()
                  if isinstance(module, Qwen3MoeDecoderLayer)}
        if set(layers) != set(range(48)):
            raise RuntimeError("Expected the verified 48-layer Qwen3 model")
        destination = Path(path)
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.glob("layer-*-chunk-*.pt")):
            raise RuntimeError("Real activation capture destination must be empty")
        self._bw_rms_records = {layer: [] for layer in LAYERS}
        self._bw_rms_handles = []
        for layer in LAYERS:
            post = layers[layer].post_attention_layernorm

            def observe(module, args, kwargs, n=layer):
                _capture_inputs(module, args, kwargs, layer=n,
                                records=self._bw_rms_records[n], destination=destination)

            self._bw_rms_handles.append(post.register_forward_pre_hook(observe, with_kwargs=True))
        return list(LAYERS)

    def finish_post_attention_capture(self):
        for handle in self._bw_rms_handles:
            handle.remove()
        sizes = {layer: len(records) for layer, records in self._bw_rms_records.items()}
        if sizes != {layer: 4 for layer in LAYERS}:
            raise RuntimeError(f"Missing real prefill captures: {sizes}")
        return [record for layer in LAYERS for record in self._bw_rms_records[layer]]
