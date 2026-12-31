"""Independent control for rounding of the eight route accumulations."""


def host_sums(y, weights):
    # Each BF16 x FP32 product needs <= 32 significant bits. FP64 is
    # sufficient to investigate when static hardware roundings occur.
    x = y.detach().cpu().reshape(-1, 8, 2048).double()
    p = weights.detach().cpu().reshape(-1, 8, 1).double()
    products = x * p
    seq = products[:, 0].float()
    fused = seq.clone()
    for j in range(1, 8):
        seq = seq + products[:, j].float()
        fused = (fused.double() + products[:, j]).float()
    return dict(
        separate=seq.bfloat16(),
        fused=fused.bfloat16(),
        tree=products.float().sum(1).bfloat16(),
        wide=products.sum(1).bfloat16(),
    )
