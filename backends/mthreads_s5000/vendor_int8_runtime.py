"""Route the W8A8 checkpoint to the image's existing Triton kernels on MUSA."""

from functools import cache


@cache
def install():
    from vllm.model_executor.layers.quantization.compressed_tensors import compressed_tensors as config
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes import compressed_tensors_w8a8_int8 as linear
    from vllm.model_executor.layers.quantization.kernels.scaled_mm.triton import TritonScaledMMLinearKernel
    from vllm.platforms import current_platform

    if current_platform.device_type != "musa":
        raise RuntimeError("the vendor INT8 route is only enabled on MUSA")

    class VendorW8A8Int8Scheme(config.CompressedTensorsW8A8Int8):
        @classmethod
        def get_min_capability(cls):
            return 0

    def choose_vendor_kernel(layer_config):
        if not layer_config.is_channelwise or layer_config.is_static_input_scheme or not layer_config.input_symmetric:
            raise ValueError("expected channelwise weights and dynamic symmetric activations")
        return TritonScaledMMLinearKernel

    # Register the image's stock Triton kernels explicitly for arch=31. Keep
    # the native CLI arm intact so its default compatibility can be measured.
    config.CompressedTensorsConfig.get_min_capability = classmethod(lambda cls: 0)
    config.CompressedTensorsW8A8Int8 = VendorW8A8Int8Scheme
    linear.choose_scaled_mm_linear_kernel = choose_vendor_kernel
