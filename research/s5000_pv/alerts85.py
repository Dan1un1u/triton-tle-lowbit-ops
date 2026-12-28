"""On-device anomaly trigger for *untimed* R44 layer comparisons.

Save numerical inputs at the point of disagreement, before out.copy_(ref).
Never copy prompts, tokenizer data, or raw tensors into exportable evidence.
"""
import json
import math
import os
from pathlib import Path


LIMIT = 3  # per engine, not per request
CONTROL = (212, 16, 16384)  # request, zero-based layer, total KV length


def classify(err2, norm2):
    if not math.isfinite(err2) or not math.isfinite(norm2):
        return "nonfinite", None
    if err2 < 0 or norm2 <= 0:
        return "invalid-energy", None
    l2 = math.sqrt(err2 / norm2)
    if not math.isfinite(l2):
        return "nonfinite", None
    return ("drift" if l2 >= 0.01 else "ok"), l2


def write_new(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, allow_nan=False, sort_keys=True, indent=2)
        file.write("\n")


class Watch:
    def __init__(self, base, control):
        self.base = Path(base)
        self.base.mkdir(mode=0o700, exist_ok=False)
        self.control = control
        self.total = 0
        self.current = None

    def start(self, index, key):
        assert self.current is None and 0 <= index < 384
        assert Path(__file__).with_name("request_ids.txt").read_text().splitlines()[index] == key
        self.current = dict(index=index, input_hash=key, checked=0, events=[])
        self.visited = set()

    def inspect(self, binding, pos, args, output, frozen, energies, mixed):
        # Called only on the scan branch, never in the formal performance run.
        assert self.current is not None and binding.scan and binding.adaptive
        row = self.current
        ctx = args[-2]
        assert ctx in (8192, 16384, 24576, 32768) and 0 <= pos < 48
        assert mixed == (ctx > 8192 and pos not in (4, 14, 45))
        assert (pos, ctx) not in self.visited
        self.visited.add((pos, ctx))
        row["checked"] += 1
        reason, l2 = classify(*energies.tolist())
        control = self.control and (row["index"], pos, ctx) == CONTROL
        if reason == "ok" and not control:
            return
        event = dict(layer=pos, context=ctx, fp8=mixed, l2=l2, reason=reason, control=control)
        event["saved"] = self.total < LIMIT
        if event["saved"]:
            name = f'{row["index"]}-{pos}-{ctx}'
            self._capture(self.base/name, binding, pos, args, output, frozen, event)
            event["folder"] = name
            self.total += 1
        row["events"].append(event)
        if reason in ("nonfinite", "invalid-energy"):
            # No PID recovery or automatic retry on a potentially unhealthy device.
            raise FloatingPointError(f"R44 {reason}, request={row['index']} layer={pos} context={ctx}")

    def _capture(self, folder, binding, pos, args, output, frozen, event):
        import torch
        from .sharing56 import snapshot
        from .witness73 import digest

        row = self.current
        ctx = args[-2]
        # Both results are copied before forwarding. No recomputed inputs.
        values = dict(candidate=output.detach().cpu().contiguous(),
                      frozen=frozen.detach().cpu().contiguous())
        if event["fp8"]:
            values["meta"] = binding.centers[pos].detach().cpu().contiguous()
        snapshot(args, pos, folder)
        with (folder/"outputs.pt").open("xb") as file:
            torch.save(values, file)
        data = torch.load(folder/f"prefill-kv{ctx}-layer{pos}.pt", weights_only=True, map_location="cpu")
        inputs = {k:digest(v.reshape(-1)) for k,v in data.items() if isinstance(v,torch.Tensor)}
        record = dict(event, index=row["index"], input_hash=row["input_hash"], inputs=inputs,
                      softmax_scale=data["softmax_scale"], page_capacity=data["page_capacity"],
                      outputs={k:digest(v) for k,v in values.items()},
                      candidate=binding.hashes, guard=binding.fp_hashes,
                      variant=binding.name if event["fp8"] else binding.cfg["guard"]["variant"],
                      board=os.environ["MTHREADS_VISIBLE_DEVICES"],
                      v_factor=16 if event["fp8"] and pos in binding.range_layers else 1,
                      zero_center=event["fp8"] and pos==0)
        write_new(folder/"record.json", record)

    def finish(self):
        assert len(self.visited) == self.current["checked"] == 192
        row = self.current
        self.current = None
        return row
