"""CPU PyTorch oracles for dense, grouped and routed W8A8 projections."""
import torch


def scaled_int8_gemm_reference(activation, weight, activation_scale, weight_scale, *, output_dtype=torch.float16):
    accum = (activation.double() @ weight.double().T).to(torch.int32)
    return (accum.float() * activation_scale.float().reshape(-1, 1)
            * weight_scale.float().reshape(1, -1)).to(output_dtype)


def grouped_int8_gemm_reference(activation, weight, activation_scale, weight_scale, offsets, *, output_dtype):
    ends, _ = offsets
    weight_scale = weight_scale.reshape(weight.shape[:2])
    output = torch.empty((len(activation), weight.shape[1]), dtype=output_dtype, device=activation.device)
    start = 0
    for expert, stop in enumerate(ends.tolist()):
        output[start:stop] = scaled_int8_gemm_reference(
            activation[start:stop], weight[expert], activation_scale[start:stop], weight_scale[expert],
            output_dtype=output_dtype)
        start = stop
    return output


def indexed_expert_int8_gemm_reference(activation, weight, activation_scale, weight_scale, expert_ids, *, output_dtype):
    weight_scale = weight_scale.reshape(weight.shape[:2])
    result = []
    for route, expert in enumerate(expert_ids.tolist()):
        row = 0 if len(activation) == 1 else route
        result.append(scaled_int8_gemm_reference(activation[row:row + 1], weight[expert],
                                                 activation_scale[row:row + 1], weight_scale[expert],
                                                 output_dtype=output_dtype))
    return torch.cat(result)
