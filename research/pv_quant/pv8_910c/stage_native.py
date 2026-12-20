"""Build a native compressed-tensors W8A8 control from the unmodified BF16 harness.

Reuse the checkpoint slot, pinned image, graph counter, trajectory, scheduler
and external scorers. Do not install any C8 overlay, C8 Decode or PV kernel.
All generated files go to a private, previously absent directory.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import shutil

PINS = {
    "long": (
        "prepare_longbench", "e510eae097d4369bcc1b516ba60deb36a7664e538e3f84b4353c0f7e2000a610",
        "c87c04cc47e3b0b82e4e8f8197941cf5384ebc53482194acadd04d7cc629d1f6",
    ),
    "short": (
        "prepare_short_qa", "360f9f349a694b6af4217a29d77d8ce1ca99fc5cb6503f8e469bffdd51815064",
        "ba290e1f3e3997d373459913a4de2dbc59e77aaf854e61a47d44bce8202128a2",
    ),
    "lookup": (
        "record_protocol", "858555e582618a07e898e03f24b20e2e62a506897e7d1a552de7d5e26f53f754",
        "31b97f40d0f6961635d6a225a16507f70d1d251bdc747384a0aba4adbca0cc7d",
    ),
}
LIVE = "67c4ea6a74be158338f6767a2b40d00155a59ece70b5aa5ef7995dee07764eb6"
NAME = "native_w8.py"

WORKER = '''
        def pv_native_backend(self):
            import inspect
            import json
            from hashlib import sha256
            from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl

            def kind(x):
                return type(x).__module__ + "." + type(x).__qualname__

            def desc(x):
                return dict(dtype=str(x.dtype), shape=list(x.shape))

            # Read only model metadata. No forward hooks or custom operators.
            layers = {}
            sources = {}
            for path, obj in self.model_runner.model.named_modules():
                impl = getattr(obj, "impl", None)
                if isinstance(impl, AscendAttentionBackendImpl) and hasattr(obj, "layer_name"):
                    index = int(obj.layer_name.split(".")[2])
                    assert index not in layers and not impl.enable_c8_quant
                    assert not hasattr(impl, "_flagos_c8_overlay")
                    layers[index] = kind(impl)
                if path.endswith("qkv_proj") or hasattr(obj, "w13_weight"):
                    q = getattr(obj, "quant_method", None)
                    keys = ("weight",) if path.endswith("qkv_proj") else ("w13_weight", "w2_weight")
                    entry = [kind(obj), kind(q), kind(getattr(q,"scheme", None))]
                    weights = [desc(getattr(obj,k)) for k in keys]
                    sources[path] = [entry, weights]

            # Check the materialized cache rather than inferring its dtype from Q.
            def leaves(x):
                if isinstance(x, torch.Tensor):
                    yield x
                elif isinstance(x, (list, tuple, dict)):
                    for child in (x.values() if isinstance(x,dict) else x):
                        yield from leaves(child)

            from collections import Counter
            cached = Counter(str(t.dtype) for t in leaves(self.model_runner.kv_caches))
            backend = sha256(Path(inspect.getsourcefile(AscendAttentionBackendImpl)).read_bytes()).hexdigest()
            print("NATIVE_METHODS", self.rank, len(layers), len(sources),
                  list(sources.items())[:2], cached, flush=True)
            assert len(layers) == 48 and sorted(layers) == list(range(48))
            assert len(set(layers.values())) == 1
            assert os.environ["FLAGOS_DECODE_ARM"] == "w8a8"
            assert os.environ["FLAGOS_DECODE_PREFIX"] == "0"
            assert os.environ["USE_FLAGGEMS"] == "0"
            assert not any(s in sys.modules for s in ("c8_vllm_overlay","live_probe","tle_moe_runtime"))
            return dict(rank=self.rank, projection=sources, attention=layers[0],
                        count=len(layers), attn_file=backend, cache=dict(cached))

'''

OBSERVE = '''
    from hashlib import sha256

    def signed(file):
        return sha256(Path(file).read_bytes()).hexdigest()

    def inspect_native():
        out = sorted(engine.collective_rpc("pv_native_backend", timeout=60),
                     key=lambda v: v["rank"])
        assert [i["rank"] for i in out] == [0,1]
        return out

    group = json.loads(Path("/models/int8/config.json").read_bytes())["quantization_config"]
    assert group["quant_method"] == "compressed-tensors" and group["kv_cache_scheme"] is None
    assert group["format"] == "int-quantized" and list(group["config_groups"]) == ["group_0"]
    scheme = group["config_groups"]["group_0"]
    for side, dynamic, strategy in (("weights", False,"channel"),("input_activations",True,"token")):
        obj = scheme[side]
        assert obj["type"] == "int" and obj["num_bits"] == 8 and obj["symmetric"]
        assert obj["dynamic"] is dynamic and obj["strategy"] == strategy
    assert set(group["ignore"]) == {"model.layers.%d.mlp.gate"%i for i in range(48)} | {"lm_head"}
    data["identity"] = dict(worker=signed(__file__), scorer=signed(HERE / "paired_tasks.py"),
                            backend=inspect_native(), method=group["quant_method"],
                            telemetry=signed("/tracecode/decode_telemetry.py"),
                            prefix=signed("/prefix/decode_prefix_worker.py"))
'''


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def one(text, key, change):
    assert text.count(key) == 1, key
    return text.replace(key, change)


def code(src, mode):
    helper, baseline, scorer = PINS[mode]
    file = src / "float_control.py"
    assert digest(file) == baseline and digest(src / "paired_tasks.py") == scorer
    assert digest(src / "live.py") == LIVE
    text = file.read_text(encoding="utf8")
    assert f"from {helper} import DATA," in text
    text = one(text, "Original BF16 control, separate from the W8A8 C8/PV comparison.",
               "Native W8A8 control, without C8 or PV replacements.")
    assert text.count('"bf16"') == 3
    text = text.replace('"bf16"', '"w8a8"').replace("float_control.", "native_w8.")
    text = one(text, "        def pv_metrics(self):", WORKER + "        def pv_metrics(self):")
    text = one(text, "    def status():", OBSERVE + "\n    def status():")
    text = one(text, '    data["completed"] = True',
               '    assert data["identity"]["backend"] == inspect_native()\n    data["completed"] = True')
    text = one(text, '    parser.add_argument("--only",', '    parser.add_argument("--only", nargs="+",')
    text = one(text, 'if a.only and b["file"] != a.only:', 'if a.only and b["file"] not in a.only:')
    text = one(text, "    assert blocks\n", '''    assert blocks and a.only
    assert [b["file"] for b in blocks] == a.only
    assert sum(b["count"] for b in blocks) <= 512
''')
    # Only the private copy is changed. Keep the original launcher digest check.
    text = one(text, '        ("flock -w 1600 9",', '''        ("FLAGOS_DECODE_ARM=bf16 ", "FLAGOS_DECODE_ARM=w8a8 "),
        ("name=c8-decode-host-reference-v1-bf16-", "name=native-w8a8-"),
        ("flock -w 1600 9",''')
    text = one(text, '    dest = root / folder / "bf16-after/default"', '''    shell = sh.read_text()
    assert shell.count("bf16.json") == 2
    sh.write_text(shell.replace("bf16.json","native.json"))
    dest = root / folder / "bf16-after/default"''')
    text = one(text, 'm.read(dest / "bf16.json")', 'm.read(dest / "native.json")')
    text = one(text, '"PV_FLOAT",', '"NATIVE_W8",')
    compile(text, NAME, "exec")
    return text


def stage(src, target, mode):
    text = code(src, mode)
    helper, _, _ = PINS[mode]
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in ("live.py", "paired_tasks.py", helper + ".py"):
        shutil.copyfile(src / name, target / name)
    (target / NAME).write_bytes(text.encode("utf8"))
    return digest(target / NAME)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=PINS)
    p.add_argument("runner", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    print("Native worker", stage(a.runner, a.dest, a.mode))
