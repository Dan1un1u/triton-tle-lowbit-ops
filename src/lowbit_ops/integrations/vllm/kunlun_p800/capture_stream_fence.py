"""Fence startup work before vLLM enters the graph side stream."""
import inspect
import textwrap

from vllm.v1.worker import gpu_model_runner


def install_capture_stream_fence():
    runner_cls = gpu_model_runner.GPUModelRunner
    original = inspect.unwrap(runner_cls.capture_model)
    if original.__code__.co_filename == "<p800-capture-stream-fence>":
        return
    source = textwrap.dedent(inspect.getsource(original))
    old = '''    with self._freeze_gc(), graph_capture(device=self.device):
        torch.accelerator.synchronize()
        torch.accelerator.empty_cache()'''
    new = '''    print("P800_CAPTURE_PRE_SWITCH_DEVICE_FENCE_BEGIN", flush=True)
    torch.accelerator.synchronize()
    print("P800_CAPTURE_PRE_SWITCH_DEVICE_FENCE_DONE", flush=True)
    with self._freeze_gc(), graph_capture(device=self.device):
        print("P800_CAPTURE_SIDE_STREAM_FENCE_BEGIN", flush=True)
        torch.cuda.current_stream(device=self.device).synchronize()
        print("P800_CAPTURE_SIDE_STREAM_FENCE_DONE", flush=True)
        torch.accelerator.empty_cache()'''
    assert source.count(old) == 1, "The installed capture boundary differs from the audited source"
    namespace = vars(gpu_model_runner).copy()
    exec(compile(source.replace(old, new), "<p800-capture-stream-fence>", "exec"), namespace)
    runner_cls.capture_model = namespace["capture_model"]
