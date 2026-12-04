import json
import traceback
from pathlib import Path
import torch

details = {}
try:
    torch.cuda.set_device(0)
    count = 4096 * 1024
    x = torch.zeros(count, device="cuda")
    a = torch.cuda.Event(enable_timing=True, external=True)
    b = torch.cuda.Event(enable_timing=True, external=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        a.record()
        b.record()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        a.record()
        for _ in range(16):
            x.add_(1.0)
        b.record()
    elapsed = []
    for _ in range(3):
        graph.replay()
        torch.cuda.synchronize()
        elapsed.append(a.elapsed_time(b))
    details.update(external_events=all(t > 0 for t in elapsed) and x[0].item() == 48.,
                   elapsed_ms=elapsed, value=x[0].item(), torch=str(torch.__version__))
except Exception:
    details.update(external_events=False, error=traceback.format_exc(limit=7))
print(json.dumps(details), flush=True)
Path("/reports/graph-events.json").write_text(json.dumps(details, indent=2))
