"""Isolated vLLM prefill gate/up replacement for the fixed W8A8 model and routing ABI."""

from bisect import bisect_right
from hashlib import sha256
import inspect
import json
from pathlib import Path

import torch
import torch_npu

from bench_decode_gate_up import read_gate_up
from e2e_bench_common import CHUNK, INPUT_TOKENS


LAYERS = 48
STEPS = INPUT_TOKENS // CHUNK
ROWS = CHUNK * 8
CHANNELS = 768
EXPERTS = 128
K = 2048
CHECKPOINT = Path("/models/int8")
PINS = "0c0e67ed803356f7cdd910283dc33aa696ac9641ade1e66408cbc4d0e282af7a"
PROBED_LAYERS = (0, 2, 47)
FROZEN_OBJECTS = {
    "c8_fast_fixpipe.o": "333be1c02b2df5db62b7df3f42ef0a939684f6baa2522b8e3045e8734e8e6ac6",
    "c8_fixpipe_band.o": "edebad9cb86e5597f79a4d22d725f70a3c56b8178265c35330374e085b361ca1",
    "swiglu_band.o": "2d75f392c9b554ed8e4f0c65255ef68b7fd740c87087dfbf615094bfa0c4c9a4",
    "swiglu_row_scale.o": "093737d715d3d2b3b44e8035fe9589ed1d4399fa4c7f170987d986f86cfc2a0e",
    "tile32-tree.o": "e98bd923f8f5b3d35f8430e81ca64884242ba904e2134a1343ae33cd7359d6bf",
}


class GateHalf:
    def __init__(self, rank):
        from vllm_ascend.device.device_op import DeviceOperator

        self.rank = rank
        self.calls = 0
        self.sampling = False
        self.fused = False
        self.fused_calls = 0
        from swiglu_quant_native_runtime import NativeSwiGLU
        self.fused_tail = NativeSwiGLU("/swiglu-vec/swiglu-quant.o")
        assert sha256(self.fused_tail.binary).hexdigest() == "3dc089e20bb17771422ed9f601a71d3e2655da4e8420bf55cb9a80bcb1b29f8f"
        self.candidate_tail = NativeSwiGLU("/prefill-swiglu-candidate/tile32-tree.o", tile_rows=32)
        from c8_fixpipe_runtime import C8Fixpipe
        self.fixpipe = C8Fixpipe()
        from c8_pipeline_runtime import C8Pipeline
        self.pipeline = C8Pipeline(self.fixpipe, 8)
        loaded = {
            "c8_fast_fixpipe.o": sha256(self.fixpipe.cube.binary).hexdigest(),
            "c8_fixpipe_band.o": sha256(self.pipeline.cube.binary).hexdigest(),
            "swiglu_band.o": sha256(self.pipeline.vector.binary).hexdigest(),
            "swiglu_row_scale.o": sha256(self.fixpipe.tail.binary).hexdigest(),
            "tile32-tree.o": sha256(self.candidate_tail.binary).hexdigest(),
        }
        self.pipeline_sha256 = loaded["c8_fixpipe_band.o"]
        worker_dir = Path("/mid-ab")
        manifest_path = worker_dir / "c8-candidate.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
        expected = FROZEN_OBJECTS if manifest is None else manifest["native_objects"]
        if loaded != expected:
            raise RuntimeError(f"Rank {rank} loaded unexpected C8 objects: {loaded}")
        self.candidate_artifacts = {}
        if manifest is not None:
            sources = {}
            for cls in (GateHalf, C8Fixpipe, C8Pipeline, NativeSwiGLU):
                path = Path(inspect.getsourcefile(cls)).resolve()
                digest = sha256(path.read_bytes()).hexdigest()
                if path.parent != worker_dir or digest != manifest["worker_files"].get(path.name):
                    raise RuntimeError(f"Rank {rank} loaded unexpected C8 worker source: {path}")
                sources[path.name] = digest
            self.candidate_artifacts = {"native_objects": loaded, "worker_files": sources}
        self.use_prefill_candidate = False
        self.candidate_calls = 0
        self.candidate_fallbacks = 0
        self.full_checks = {}
        self.snapshots = {}
        self.scales = {}
        self.unmatched = {}
        self.op_sha256 = sha256(Path(inspect.getsourcefile(DeviceOperator)).read_bytes()).hexdigest()
        original = DeviceOperator.npu_grouped_matmul_swiglu_quant
        signature = inspect.signature(original)

        def run(*args, **kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            slots = dict(bound.arguments)
            for key, parameter in signature.parameters.items():
                if parameter.kind is inspect.Parameter.VAR_KEYWORD:
                    slots.update(slots.pop(key, {}))
            known = {"x", "weight", "group_list", "weight_scale", "x_scale"}
            if not known.issubset(slots):
                raise RuntimeError(f"Unrecognized grouped gate ABI: {signature}")
            x, w, groups, ws, xs = (slots[k] for k in ("x", "weight", "group_list", "weight_scale", "x_scale"))
            if not (
                x.dtype == w.dtype == torch.int8 and x.shape == (ROWS, K)
                and w.shape == (EXPERTS, K, CHANNELS) and ws.shape == (EXPERTS, CHANNELS)
                and xs.numel() == ROWS and xs.dtype == torch.float32
                and groups.shape == (EXPERTS,) and groups.dtype == torch.int64
                and slots.get("bias") is None and not slots.get("swiglu_limit") and not slots.get("use_mxfp_quant")
                and torch_npu.get_npu_format(w) == 29
            ):
                if x.shape[0] == ROWS:
                    key = str((tuple(x.shape), str(x.dtype), tuple(w.shape), str(w.dtype), tuple(ws.shape),
                               str(ws.dtype), tuple(xs.shape), str(xs.dtype), tuple(groups.shape),
                               str(groups.dtype), slots.get("swiglu_limit")))
                    self.unmatched[key] = self.unmatched.get(key, 0) + 1
                return original(*args, **kwargs)
            layer = self.calls % LAYERS
            chunk = self.calls // LAYERS % STEPS
            key = ws.data_ptr()
            if key not in self.scales:
                self.scales[key] = ws, ws.float().contiguous()
            weights_scale = self.scales[key][1]
            inspect_output = self.sampling and chunk == STEPS - 1 and layer in PROBED_LAYERS
            token_scale = xs.reshape(-1)
            if self.fused:
                if self.use_prefill_candidate:
                    scaled_weight, gain, quant, scale = self.pipeline.run(x, w, weights_scale, groups, token_scale)
                    self.candidate_calls += 1
                else:
                    scaled_weight, gain = self.fixpipe.projection(x, w, weights_scale, groups)
                    quant, scale = self.fixpipe.quant(scaled_weight, token_scale, gain)
                self.fused_calls += 1
                if inspect_output:
                    hidden = scaled_weight.float() * (token_scale * gain)[:, None]
                    gate, up = hidden.chunk(2, dim=-1)
                    activation = (torch.nn.functional.silu(gate) * up).half()
            else:
                hidden, = torch_npu.npu_grouped_matmul(
                    x=[x], weight=[w], scale=[weights_scale], per_token_scale=[token_scale],
                    group_list=groups, group_list_type=0, split_item=2, group_type=0, output_dtype=torch.float16,
                )
                activation = torch_npu.npu_swiglu(hidden)
                quant, scale = torch_npu.npu_dynamic_quant(activation)
            self.calls += 1
            if inspect_output:
                self.record(layer, x, weights_scale, xs, groups, hidden, activation, quant, scale)
                if layer in (0, LAYERS - 1):
                    self.full_checks[layer] = self.verify_full_tail(layer, hidden, quant, scale)
            return quant, scale, None

        DeviceOperator.npu_grouped_matmul_swiglu_quant = staticmethod(run)

    def record(self, layer, codes, scales, token, groups, preact, swiglu, out, out_scales):
        bounds = groups.cpu().tolist()
        assert all(a <= b for a, b in zip(bounds, bounds[1:])) and bounds[-1] == ROWS
        sampled = sorted({0, ROWS - 1, *(ROW for i in (0, 12, 32, 64, 96) if bounds[i] < ROWS
                                       for ROW in (bounds[i], max(0, bounds[i] - 1)))})
        expert = torch.tensor([bisect_right(bounds, row) for row in sampled])
        indices = torch.tensor(sampled, dtype=torch.int64, device=codes.device)
        take = lambda tensor: tensor.index_select(0, indices).cpu()
        assert layer not in self.snapshots
        self.snapshots[layer] = (
            expert, take(codes), scales.cpu()[expert], take(token.reshape(-1)),
            take(preact), take(swiglu), take(out), take(out_scales.reshape(-1)),
        )

    def status(self):
        return dict(rank=self.rank, calls=self.calls, unmatched=self.unmatched,
                    implementation_sha256=self.op_sha256, fused=self.fused, fused_calls=self.fused_calls,
                    prefill_candidate=self.use_prefill_candidate, candidate_calls=self.candidate_calls,
                    candidate_fallbacks=self.candidate_fallbacks, candidate_sha256=self.pipeline_sha256,
                    candidate_artifacts=self.candidate_artifacts)

    def start_sampling(self):
        self.sampling = True
        self.snapshots = {}
        self.full_checks = {}

    @torch.inference_mode()
    def verify_full_tail(self, layer, hidden, codes, scales):
        """Check every output in this real Prefill call with independent CPU PyTorch."""
        sum_error, sum_ref, scale_error, scale_ref = 0.0, 0.0, 0.0, 0.0
        matches = 0
        assert tuple(codes.shape) == (hidden.shape[0], 384) and codes.dtype == torch.int8
        assert tuple(scales.shape) == (hidden.shape[0],) and scales.dtype == torch.float32
        for start in range(0, hidden.shape[0], 8192):
            stop = min(start + 8192, hidden.shape[0])
            gate, up = hidden[start:stop].cpu().float().chunk(2, dim=-1)
            activation = (torch.nn.functional.silu(gate) * up).half().float()
            ref_scale = activation.abs().amax(dim=1) / 127.0
            divisor = torch.where(ref_scale > 0, ref_scale, 1.0)
            ref_codes = (activation / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
            actual_codes = codes[start:stop].cpu()
            actual_scale = scales[start:stop].cpu()
            assert torch.isfinite(actual_scale).all() and (actual_scale >= 0).all()
            assert (actual_codes >= -127).all()
            reference = ref_codes.float() * ref_scale[:, None]
            actual = actual_codes.float() * actual_scale[:, None]
            sum_error += (actual.double() - reference.double()).square().sum().item()
            sum_ref += reference.double().square().sum().item()
            scale_error += (actual_scale.double() - ref_scale.double()).square().sum().item()
            scale_ref += ref_scale.double().square().sum().item()
            matches += (actual_codes == ref_codes).sum().item()
        assert sum_ref > 0 and scale_ref > 0
        l2 = (sum_error / sum_ref) ** 0.5
        assert l2 < 0.01, (self.rank, layer, l2)
        return dict(layer=layer, rows=hidden.shape[0], values=codes.numel(), code_matches=matches,
                    relative_l2=l2, scale_relative_l2=(scale_error / scale_ref) ** 0.5)

    def verify(self):
        sha = sha256((CHECKPOINT / "model.safetensors.index.json").read_bytes()).hexdigest()
        assert sha == PINS and sorted(self.snapshots) == list(PROBED_LAYERS), (sha, sorted(self.snapshots))
        results = []
        for layer, values in self.snapshots.items():
            expert, x, channel_scale, token_scale, delivered_half, delivered_swiglu, quant, out_scale = values
            weights, _ = read_gate_up(CHECKPOINT, self.rank, layer)
            raw = torch.cat([a.reshape(1, -1).int() @ weights[e].int()
                             for a, e in zip(x, expert.tolist(), strict=True)])
            x16 = (raw.float() * channel_scale * token_scale[:, None]).half()
            ga, up = x16.float().chunk(2, dim=-1)
            ref_value = (torch.nn.functional.silu(ga) * up).half().float()
            ref_scale = ref_value.abs().amax(1) / 127.0
            divisor = torch.where(ref_scale > 0.0, ref_scale, 1.0)
            ref_codes = (ref_value / divisor[:, None]).round().clamp(-127, 127).to(torch.int8)
            ref = ref_codes.float() * ref_scale[:, None]
            actual = quant.float() * out_scale[:, None]
            error = float((actual - ref).norm() / ref.norm().clamp_min(1e-12))
            half_error = float((delivered_half.float() - x16.float()).norm() / x16.float().norm().clamp_min(1e-12))
            act_error = float((delivered_swiglu.float() - ref_value).norm() / ref_value.norm().clamp_min(1e-12))
            assert torch.isfinite(actual).all().item() and error < 0.01 and half_error < 0.001, (layer, error, half_error)
            results.append(dict(layer=layer, rows=quant.shape[0], int8_matches=int((quant == ref_codes).sum()),
                                relative_l2=error, preact_l2=half_error, swiglu_l2=act_error))
        assert sorted(self.full_checks) == [0, LAYERS - 1], self.full_checks
        zeros = torch.zeros((32, CHANNELS), device=f"npu:{torch.npu.current_device()}", dtype=torch.float16)
        token = torch.ones(32, device=zeros.device, dtype=torch.float32)
        code, scale = self.fixpipe.quant(zeros, token, 1.0)
        assert tuple(code.shape) == (32, 384) and tuple(scale.shape) == (32,)
        assert int(code.count_nonzero()) == int(scale.count_nonzero()) == 0
        self.sampling = False
        return dict(rank=self.rank, fused=self.fused, checks=results,
                    prefill_candidate=self.use_prefill_candidate,
                    full_checks=list(self.full_checks.values()), zero_rows=32)
