"""Preserve W8A8 expert steps before the Kunlun loader converts them to maxima."""


def snapshot_expert_steps(layer):
    # detach() and contiguous() alone may both share the original storage.
    # Keep the original shape and device, including for non-contiguous views.
    layer._flagos_gate_scale = layer.w13_weight_scale.detach().clone().contiguous()
    layer._flagos_down_scale = layer.w2_weight_scale.detach().clone().contiguous()


def audit_expert_steps(layer):
    """Optional load-time assertion for the pinned vLLM-XPU W8A8 loader."""
    import torch

    for name, steps, maxima in (
        ("gate_up", layer._flagos_gate_scale, layer.w13_weight_scale),
        ("down", layer._flagos_down_scale, layer.w2_weight_scale),
    ):
        if steps.untyped_storage().data_ptr() == maxima.untyped_storage().data_ptr():
            raise RuntimeError(f"P800 {name} quantization steps alias vendor storage")
        if not torch.equal(steps * 127.0, maxima):
            raise RuntimeError(f"P800 {name} loader did not convert steps to maxima")
    print("P800_MOE_SCALE_AUDIT ok gate_up down", flush=True)
