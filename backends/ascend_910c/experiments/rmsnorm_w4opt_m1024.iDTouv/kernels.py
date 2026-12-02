"""RMSNorm to U8 projection on Ascend, starting from a resident FP32 residual."""

import torch
import triton
import triton.experimental.tle.language as tle
import triton.language as tl

from irq_rsqrt import make_lut, reciprocal_rms_q16


def projection_tiles(rows, columns):
    if rows == 1:
        return (16, 64, 256) if columns == 3072 else (16, 128, 512)
    return (64, 128, 256)


def w4_projection_tiles(rows):
    return (16 if rows == 1 else 64, 64, 128)


@triton.jit
def _load_residual(Row, OFFSET: tl.constexpr, TILE: tl.constexpr):
    cols = OFFSET + tl.arange(0, TILE)
    tile = tle.dsa.alloc([1, TILE], tl.float32, tle.dsa.ascend.UB)
    tle.dsa.copy(Row + cols[None, :], tile, [1, TILE])
    return tl.reshape(tle.dsa.to_tensor(tile, writable=False), (TILE,))


@triton.jit
def _u8_code(affine):
    return (tl.minimum(tl.maximum(affine, 0.0), 255.0) + 0.5).to(tl.int32)


@triton.jit
def _normalize(X, Gamma, Out, eps):
    row = tl.program_id(0)
    base = row * 3072
    x0 = _load_residual(X + base, 0, 2048)
    x1 = _load_residual(X + base, 2048, 1024)
    summed = tl.sum(x0 * x0, axis=0) + tl.sum(x1 * x1, axis=0)
    rho = 1.0 / tl.sqrt(summed / 3072.0 + eps)
    c0 = tl.arange(0, 2048)
    c1 = 2048 + tl.arange(0, 1024)
    tl.store(Out + base + c0, (x0 * rho) * tl.load(Gamma + c0))
    tl.store(Out + base + c1, (x1 * rho) * tl.load(Gamma + c1))


@triton.jit
def _pack_and_reduce(X, InputI8, S, Rho, Lut, sx, zx, eps, eps_q8, FIXED: tl.constexpr):
    row = tl.program_id(0)
    base = row * 3072
    x0 = _load_residual(X + base, 0, 2048)
    x1 = _load_residual(X + base, 2048, 1024)
    inverse_scale = 1.0 / sx
    code0 = _u8_code(x0 * inverse_scale + zx)
    code1 = _u8_code(x1 * inverse_scale + zx)
    tl.store(InputI8 + base + tl.arange(0, 2048), (code0 - 128).to(tl.int8))
    tl.store(InputI8 + base + 2048 + tl.arange(0, 1024), (code1 - 128).to(tl.int8))
    centered0 = code0 - zx
    centered1 = code1 - zx
    summed = tl.sum(centered0 * centered0, axis=0) + tl.sum(centered1 * centered1, axis=0)
    tl.store(S + row, summed)
    if FIXED:
        rho = reciprocal_rms_q16(summed, eps_q8, Lut)
    else:
        real_sum = (summed.to(tl.float32) * sx) * sx
        rho = sx * (1.0 / tl.sqrt(real_sum / 3072.0 + eps))
    tl.store(Rho + row, rho)


@triton.jit
def _cube(A, B, Raw, M: tl.constexpr, N: tl.constexpr,
          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    ms = tl.program_id(0) * BM + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    a_ptrs = A + ms[:, None] * 3072 + ks[None, :]
    b_ptrs = B + ks[:, None] * N + ns[None, :]
    accum = tl.full((BM, BN), 0, tl.int32)
    for _ in range(3072 // BK):
        a = tl.load(a_ptrs, ms[:, None] < M, other=0)
        b = tl.load(b_ptrs)
        accum = tl.dot(a, b, accum, out_dtype=tl.int32)
        a_ptrs += BK
        b_ptrs += BK * N
    tl.store(Raw + ms[:, None] * N + ns[None, :], accum, ms[:, None] < M)


@triton.jit
def _unpack_w4(packed):
    byte = packed.to(tl.int16)
    low = (((byte & 15) ^ 8) - 8).to(tl.int8)
    high = ((((byte >> 4) & 15) ^ 8) - 8).to(tl.int8)
    return tl.interleave(low, high)


@triton.jit
def _cube_w4(A, Packed, Raw, M: tl.constexpr, N: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    ms = tl.program_id(0) * BM + tl.arange(0, BM)
    ns = tl.program_id(1) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK)
    packed_columns = tl.program_id(1) * (BN // 2) + tl.arange(0, BN // 2)
    a_ptrs = A + ms[:, None] * 3072 + ks[None, :]
    packed_ptrs = Packed + ks[:, None] * (N // 2) + packed_columns[None, :]
    accum = tl.full((BM, BN), 0, tl.int32)
    for _ in range(3072 // BK):
        a = tl.load(a_ptrs, ms[:, None] < M, other=0)
        b = _unpack_w4(tl.load(packed_ptrs))
        accum = tl.dot(a, b, accum, out_dtype=tl.int32)
        a_ptrs += BK
        packed_ptrs += BK * (N // 2)
    tl.store(Raw + ms[:, None] * N + ns[None, :], accum, ms[:, None] < M)


@triton.jit
def _multiply_words(x, y):
    # Treat x and y as unsigned bit patterns. Eleven-bit limbs keep every
    # multiply and carry below 2**24 on the Ascend Vector path.
    x0, x1, x2 = x & 2047, (x >> 11) & 2047, (x >> 22) & 1023
    y0, y1, y2 = y & 2047, (y >> 11) & 2047, (y >> 22) & 1023
    p0 = x0 * y0
    p1 = (p0 >> 11) + x0 * y1 + x1 * y0
    p2 = (p1 >> 11) + x0 * y2 + x1 * y1 + x2 * y0
    p3 = (p2 >> 11) + x1 * y2 + x2 * y1
    p4 = (p3 >> 11) + x2 * y2
    low = (p0 & 2047) | ((p1 & 2047) << 11) | ((p2 & 1023) << 22)
    high = ((p2 >> 10) & 1) | ((p3 & 2047) << 1) | (p4 << 12)
    return low, high


@triton.jit
def _rounded_product_q40(centered, rho, scale):
    first_low, first_high = _multiply_words(tl.abs(centered), rho)
    low, low_carry = _multiply_words(first_low, scale)
    high_low, _ = _multiply_words(first_high, scale)
    high = low_carry + high_low
    # The offline bound keeps the full product below 2**63. For negative
    # values half-up is -floor((magnitude + 2**39 - 1) / 2**40).
    bias = tl.where((centered < 0) & (low == 0), 127, 128)
    rounded = (high + bias) >> 8
    return tl.where(centered < 0, -rounded, rounded)


@triton.jit
def _project_to_u8(Raw, Correction, Rho, Scale, Out, sy, zy, N: tl.constexpr,
                   BLOCK: tl.constexpr, FIXED: tl.constexpr, SPLIT32: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = cols < N
    index = row * N + cols
    raw = tl.load(Raw + index, valid, other=0)
    correction = tl.load(Correction + cols, valid, other=0)
    centered = raw + correction
    rho = tl.load(Rho + row)
    scale = tl.load(Scale + cols, valid, other=0)
    if FIXED:
        if SPLIT32:
            rounded = _rounded_product_q40(centered, rho, scale)
        else:
            numer = (centered.to(tl.int64) * rho.to(tl.int64)) * scale.to(tl.int64)
            rounded = ((numer + (1 << 39)) >> 40).to(tl.int32)
        code = tl.minimum(tl.maximum(rounded + zy, 0), 255)
    else:
        projected = (centered.to(tl.float32) * scale) * rho
        code = _u8_code(projected / sy + zy)
    tl.store(Out + index, code.to(tl.uint8), valid)


@triton.jit
def _quantize_fp32(Projected, Output, sy, zy, LENGTH: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = index < LENGTH
    value = tl.load(Projected + index, valid, other=0)
    tl.store(Output + index, _u8_code(value / sy + zy).to(tl.uint8), valid)


class DeviceProjection:
    """Allocate all buffers before timing and keep separate outputs for each scheme."""

    def __init__(self, case, device="npu:0", dot_backend="triton", cube_tile=None,
                 fixed_backend="split32", epilogue_block=None, integer_only=False):
        self.dot_backend = dot_backend
        self.cube_tile = cube_tile
        self.epilogue_block = epilogue_block
        self.split32 = fixed_backend == "split32"
        self.weight_bits = case.weight_bits
        if dot_backend == "vendor":
            if self.weight_bits == 4:
                raise ValueError("Packed W4 projection requires the Triton kernel")
            from torch_npu import npu_quant_matmul
            self._vendor_dot = npu_quant_matmul
        elif dot_backend != "triton":
            raise ValueError(f"Unknown INT8 dot backend {dot_backend!r}")

        fixture = case.fixture
        self.rows = fixture.residual.shape[0]
        self.columns = case.weight_fp32.shape[0]
        self.sx = float(fixture.input_scale)
        self.zx = fixture.input_zero
        self.eps = float(fixture.eps)
        self.eps_q8 = case.eps_term_q8
        self.sy = float(case.output_scale)
        self.zy = case.output_zero

        def upload(values):
            return torch.from_numpy(values).to(device=device)

        def empty(shape, dtype):
            return torch.empty(shape, dtype=dtype, device=device)

        self.integer_only = integer_only
        if not integer_only:
            self.gamma = upload(fixture.gamma)
            self.weight = upload(case.weight_fp32).T
        if self.weight_bits == 4:
            self.weight_packed = upload(case.weight_packed)
        else:
            self.weight_i8 = upload(case.weight_i8.T.copy())
        self.scales = upload(case.weight_scale)
        self.multipliers = upload(case.output_multiplier_q24)
        self.correction = upload(case.correction)
        self.lut = upload(make_lut())
        if dot_backend == "vendor":
            self.vendor_scale = torch.ones(self.columns, dtype=torch.float32, device=device)
        x = upload(fixture.residual)
        packed = empty((self.rows, 3072), torch.int8)
        summed = empty((self.rows,), torch.int32)
        raw = empty((self.rows, self.columns), torch.int32)
        self.buffers = {
            "irq": {
                "x": x, "signed_input": packed, "square_sum": summed, "raw_dot": raw,
                "rho_q16": empty((self.rows,), torch.int32),
                "u8": empty((self.rows, self.columns), torch.uint8),
            },
        }
        if not integer_only:
            self.buffers["fp32"] = {
                "x": x, "norm": empty((self.rows, 3072), torch.float32),
                "projected": empty((self.rows, self.columns), torch.float32),
                "u8": empty((self.rows, self.columns), torch.uint8),
            }
            self.buffers["exact"] = {
                "x": x, "signed_input": packed, "square_sum": summed, "raw_dot": raw,
                "rho": empty((self.rows,), torch.float32),
                "u8": empty((self.rows, self.columns), torch.uint8),
            }
        self.row_views = {
            scheme: [{name: value[row:row + 1] for name, value in buffers.items()}
                     for row in range(self.rows)]
            for scheme, buffers in self.buffers.items()
        }

    def _call(self, scheme, buffers, rows):
        n = self.columns
        options = {"enable_fp_fusion": False}
        if scheme == "fp32":
            _normalize[(rows,)](buffers["x"], self.gamma, buffers["norm"], self.eps, **options)
            torch.mm(buffers["norm"], self.weight, out=buffers["projected"])
            _quantize_fp32[(triton.cdiv(rows * n, 512),)](
                buffers["projected"], buffers["u8"], self.sy, self.zy, rows * n, 512, **options,
            )
            return
        fixed = scheme == "irq"
        rho = buffers["rho_q16" if fixed else "rho"]
        _pack_and_reduce[(rows,)](
            buffers["x"], buffers["signed_input"], buffers["square_sum"], rho, self.lut,
            self.sx, self.zx, self.eps, self.eps_q8, fixed, **options,
        )
        if self.dot_backend == "triton":
            bm, bn, bk = self.cube_tile or (
                w4_projection_tiles(rows) if self.weight_bits == 4 else projection_tiles(rows, n)
            )
            grid = (triton.cdiv(rows, bm), triton.cdiv(n, bn))
            if self.weight_bits == 4:
                _cube_w4[grid](
                    buffers["signed_input"], self.weight_packed, buffers["raw_dot"],
                    rows, n, bm, bn, bk,
                    multibuffer=False,
                )
            else:
                _cube[grid](
                    buffers["signed_input"], self.weight_i8, buffers["raw_dot"],
                    rows, n, bm, bn, bk,
                )
        else:
            raw = self._vendor_dot(
                buffers["signed_input"], self.weight_i8, self.vendor_scale,
                output_dtype=torch.int32,
            )
            buffers["raw_dot"] = raw
        block = self.epilogue_block or (512 if rows == 1 else 2048)
        _project_to_u8[(rows, triton.cdiv(n, block))](
            buffers["raw_dot"], self.correction, rho, self.multipliers if fixed else self.scales,
            buffers["u8"], self.sy, self.zy, n, block, fixed, self.split32, **options,
        )

    def call(self, scheme):
        self._call(scheme, self.buffers[scheme], self.rows)

    def call_rows(self, scheme):
        for row, buffers in enumerate(self.row_views[scheme]):
            self._call(scheme, buffers, 1)
            if self.dot_backend == "vendor" and scheme != "fp32":
                self.buffers[scheme]["raw_dot"][row:row + 1].copy_(buffers["raw_dot"])

    def result(self, scheme):
        return {name: value.cpu().numpy()
                for name, value in self.buffers[scheme].items() if name not in {"x", "norm"}}
