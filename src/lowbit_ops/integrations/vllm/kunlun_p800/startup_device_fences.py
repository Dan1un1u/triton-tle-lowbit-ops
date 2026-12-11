"""Attribute outstanding device work during benchmark engine initialization."""
import inspect
import textwrap

import torch
from vllm.v1.worker import gpu_model_runner, gpu_worker


def fence(phase):
    print("P800_BOOT_FENCE_BEGIN", phase, flush=True)
    torch.accelerator.synchronize()
    print("P800_BOOT_FENCE_DONE", phase, flush=True)


def install(runner):
    cls = gpu_model_runner.GPUModelRunner
    original = inspect.unwrap(cls._allocate_kv_cache_tensors)
    if original.__code__.co_filename == "<p800-serial-cache-zero>":
        return
    source = textwrap.dedent(inspect.getsource(original))
    loop = "    for kv_cache_tensor in kv_cache_config.kv_cache_tensors:"
    assert source.count(loop) == 1
    source = source.replace(loop, '''    for index, kv_cache_tensor in enumerate(kv_cache_config.kv_cache_tensors):
        print("P800_CACHE_ZERO_BEGIN", index, kv_cache_tensor.size, flush=True)''')
    body = "        for layer_name in kv_cache_tensor.shared_by:"
    assert source.count(body) == 1
    source = source.replace(body, '''        torch.cuda.current_stream(device=self.device).synchronize()
        print("P800_CACHE_ZERO_DONE", index, flush=True)
        for layer_name in kv_cache_tensor.shared_by:''')
    namespace = vars(gpu_model_runner).copy()
    code = "from __future__ import annotations\n" + source
    exec(compile(code, "<p800-serial-cache-zero>", "exec"), namespace)
    cls._allocate_kv_cache_tensors = namespace["_allocate_kv_cache_tensors"]

    init_cache = runner.initialize_kv_cache
    def initialize_kv_cache(*args, **kwargs):
        fence("before_kv_cache")
        result = init_cache(*args, **kwargs)
        fence("after_kv_cache")
        return result
    runner.initialize_kv_cache = initialize_kv_cache

    kernel_warmup = gpu_worker.kernel_warmup
    def observed_warmup(worker):
        fence("before_kernel_warmup")
        result = kernel_warmup(worker)
        fence("after_kernel_warmup")
        return result
    gpu_worker.kernel_warmup = observed_warmup
