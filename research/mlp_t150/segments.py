"""Column partition preserves reduction order. Enqueue the next column group while TP runs."""

import torch
import mlp_kernels as mk


def local(layer, x, s, routes, meta, weights, ixf, start, width):
    z = mk.columns(layer, x, s, routes, meta, start, width)
    return ixf.moe_output_reduce_sum(
        input=z.view(8192, 8, width), topk_weight=weights, scaling_factor=1.0
    )


def pipeline(
    layer, x, s, routes, counts, weights, ixf, allreduce, partitions, stream=None
):
    default = torch.cuda.current_stream()
    segments = []
    width = 2048 // partitions
    meta = mk.metadata(counts)
    for j in range(partitions):
        y = local(layer, x, s, routes, meta, weights, ixf, j * width, width)
        if stream is None:
            segments.append(allreduce(y))
        else:
            stream.wait_stream(default)
            with torch.cuda.stream(stream):
                y.record_stream(stream)
                segments.append(allreduce(y))
    if stream is not None:
        default.wait_stream(stream)
        for t in segments:
            t.record_stream(default)
    return torch.cat(segments, dim=1) if partitions > 1 else segments[0]
