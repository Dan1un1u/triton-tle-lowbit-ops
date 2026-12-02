"""Decode packed W4 into contiguous B tiles for an INT8 Cube projection."""

import triton
import triton.language as tl

from packed_opt import _unpack_byte, _unpack_word_bytes, _unpack_word_fields


def scratch_shape(columns, width, cube_tile):
    """Return the INT8 scratch shape [N tile, K tile, K lane, N lane]."""
    _, block_n, block_k = cube_tile
    if columns % block_n or width % block_k:
        raise ValueError("The weight shape must divide into complete Cube tiles")
    return columns // block_n, width // block_k, block_k, block_n


@triton.jit
def _decode_into_cube_tiles(Packed, Scratch, K_TILES: tl.constexpr, K: tl.constexpr,
                            DN: tl.constexpr, DK: tl.constexpr, CN: tl.constexpr,
                            CK: tl.constexpr, PACK_BITS: tl.constexpr, WORD_BYTES: tl.constexpr):
    decode_k = tl.program_id(0)
    decode_n = tl.program_id(1)
    words_per_row: tl.constexpr = DN // (PACK_BITS // 4)
    k_lanes = tl.arange(0, DK)
    n_lanes = tl.arange(0, DN)
    words = tl.arange(0, words_per_row)
    packed_base = Packed + (decode_n * (K // DK) + decode_k) * DK * words_per_row
    encoded = tl.load(packed_base + k_lanes[:, None] * words_per_row + words[None, :])
    if PACK_BITS == 8:
        decoded = _unpack_byte(encoded)
    elif WORD_BYTES:
        decoded = _unpack_word_bytes(encoded, DK, DN)
    else:
        decoded = _unpack_word_fields(encoded)

    start_k = decode_k * DK
    start_n = decode_n * DN
    if CK % DK == 0 and CN % DN == 0:
        tile_index = (start_n // CN) * K_TILES + (start_k // CK)
        local_base = (start_k % CK) * CN + (start_n % CN)
        output_tile = Scratch + tile_index * CK * CN + local_base
        tl.store(output_tile + k_lanes[:, None] * CN + n_lanes[None, :], decoded)
    else:
        absolute_k = start_k + k_lanes
        absolute_n = start_n + n_lanes
        k_offsets = (absolute_k // CK) * CK * CN + (absolute_k % CK) * CN
        n_offsets = (absolute_n // CN) * K_TILES * CK * CN + (absolute_n % CN)
        tl.store(Scratch + k_offsets[:, None] + n_offsets[None, :], decoded)


@triton.jit
def _cube_from_tiled_int8(A, Scratch, Raw, M: tl.constexpr, N: tl.constexpr,
                         K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                         BK: tl.constexpr):
    block_n = tl.program_id(1)
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n_lanes = tl.arange(0, BN)
    k_lanes = tl.arange(0, BK)
    activation_ptrs = A + m[:, None] * K + k_lanes[None, :]
    weight_base = Scratch + block_n * (K // BK) * BK * BN
    weight_ptrs = weight_base + k_lanes[:, None] * BN + n_lanes[None, :]
    accum = tl.full((BM, BN), 0, tl.int32)
    for _ in range(K // BK):
        activation = tl.load(activation_ptrs, m[:, None] < M, other=0)
        weight = tl.load(weight_ptrs)
        accum = tl.dot(activation, weight, accum, out_dtype=tl.int32)
        activation_ptrs += BK
        weight_ptrs += BK * BN
    n = block_n * BN + n_lanes
    tl.store(Raw + m[:, None] * N + n[None, :], accum, m[:, None] < M)


def launch_decode_tiled(weight_packed, decoded_scratch, columns, pack_tile, cube_tile,
                        pack_bits, *, word_vector=False):
    """Decode signed packed weights directly into the Cube B tile layout."""
    _, decode_n, decode_k = pack_tile
    _, cube_n, cube_k = cube_tile
    k_tiles = decoded_scratch.shape[1]
    width = k_tiles * cube_k
    grid = (width // decode_k, columns // decode_n)
    return _decode_into_cube_tiles[grid](
        weight_packed, decoded_scratch, k_tiles, width, decode_n, decode_k,
        cube_n, cube_k, pack_bits, word_vector, multibuffer=False, enable_fp_fusion=False,
    )


def launch_decode_u8_tiled(weight_packed, decoded_scratch, columns, pack_tile, cube_tile):
    """Decode two signed INT4 values from each byte into the Cube B tile layout."""
    return launch_decode_tiled(weight_packed, decoded_scratch, columns, pack_tile, cube_tile, 8)


def launch_cube_tiled(signed_input, decoded_scratch, raw_dot, rows, columns, cube_tile):
    """Project A8 through the same dense INT8 Cube operation with tiled weights."""
    block_m, block_n, block_k = cube_tile
    width = signed_input.shape[1]
    grid = (triton.cdiv(rows, block_m), columns // block_n)
    return _cube_from_tiled_int8[grid](
        signed_input, decoded_scratch, raw_dot, rows, columns, width,
        block_m, block_n, block_k, enable_fp_fusion=False,
    )
