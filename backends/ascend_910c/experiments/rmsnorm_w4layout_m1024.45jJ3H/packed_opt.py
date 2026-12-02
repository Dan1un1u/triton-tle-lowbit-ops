"""Tile-major W4 storage and direct unpack-to-INT8 Cube projection."""

import numpy as np
import triton
import triton.language as tl


def pack_tiled_weights(weight_i8, cube_tile, pack_bits):
    """Pack W[N,K] in [N tile, K tile, K lane, groups of N lanes] order.

    Inside a word, successively higher nibbles encode successively higher N lanes.
    The signed codes are unchanged and no per-tile padding is used.
    """
    if pack_bits not in (8, 32):
        raise ValueError("Packed words must be 8 or 32 bits")
    columns, width = weight_i8.shape
    _, block_n, block_k = cube_tile
    nibbles = pack_bits // 4
    if block_n % nibbles or columns % block_n or width % block_k:
        raise ValueError("N and K must divide into complete tiles and N into complete words")
    if weight_i8.dtype != np.int8 or weight_i8.min() < -8 or weight_i8.max() > 7:
        raise ValueError("W4 weights must contain signed INT4 codes in an INT8 array")

    tiles = weight_i8.reshape(columns // block_n, block_n, width // block_k, block_k)
    tiles = tiles.transpose(0, 2, 3, 1)
    dtype = np.uint8 if pack_bits == 8 else np.uint32
    packed = np.zeros((*tiles.shape[:-1], block_n // nibbles), dtype=dtype)
    for lane in range(nibbles):
        code = tiles[..., lane::nibbles].astype(dtype) & dtype(15)
        packed |= code << dtype(lane * 4)
    return packed


@triton.jit
def _unpack_byte(nibbles):
    word = nibbles.to(tl.int16)
    lower = (((word & 15) ^ 8) - 8).to(tl.int8)
    upper = ((((word >> 4) & 15) ^ 8) - 8).to(tl.int8)
    return tl.interleave(lower, upper)


@triton.jit
def _word_lane(word, shift: tl.constexpr):
    return (((((word >> shift) & 15).to(tl.int16)) ^ 8) - 8).to(tl.int8)


@triton.jit
def _unpack_word_fields(packed):
    word = packed.to(tl.uint32)
    lane04 = tl.interleave(_word_lane(word, 0), _word_lane(word, 16))
    lane26 = tl.interleave(_word_lane(word, 8), _word_lane(word, 24))
    lane15 = tl.interleave(_word_lane(word, 4), _word_lane(word, 20))
    lane37 = tl.interleave(_word_lane(word, 12), _word_lane(word, 28))
    even = tl.interleave(lane04, lane26)
    odd = tl.interleave(lane15, lane37)
    return tl.interleave(even, odd)


@triton.jit
def _unpack_word_bytes(packed, BK: tl.constexpr, BN: tl.constexpr):
    # Flatten the contiguous packed tile so narrow intermediates don't incur
    # line padding for every K row in the Vector UB.
    word = tl.reshape(packed, (BK * BN // 8,)).to(tl.uint32)
    even = tl.interleave(word.to(tl.uint8), (word >> 16).to(tl.uint8))
    odd = tl.interleave((word >> 8).to(tl.uint8), (word >> 24).to(tl.uint8))
    return tl.reshape(_unpack_byte(tl.interleave(even, odd)), (BK, BN))


@triton.jit
def _cube_tiled_w4(A, Packed, Raw, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   BM_TOTAL: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   PACK_BITS: tl.constexpr, WORD_BYTES: tl.constexpr):
    block_m = tl.program_id(0)
    block_n = tl.program_id(1)
    lanes_per_word: tl.constexpr = PACK_BITS // 4
    words_per_row: tl.constexpr = BN // lanes_per_word
    words_per_tile: tl.constexpr = BK * words_per_row
    m = block_m * BM_TOTAL + tl.arange(0, BM_TOTAL)
    n = block_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    w = tl.arange(0, words_per_row)
    accum = tl.full((BM_TOTAL, BN), 0, tl.int32)

    for tile_k in range(K // BK):
        activation = tl.load(A + m[:, None] * K + tile_k * BK + k[None, :],
                             m[:, None] < M, other=0)
        weight_base = Packed + (block_n * (K // BK) + tile_k) * words_per_tile
        packed = tl.load(weight_base + k[:, None] * words_per_row + w[None, :])
        if PACK_BITS == 8:
            decoded = _unpack_byte(packed)
        elif WORD_BYTES:
            decoded = _unpack_word_bytes(packed, BK, BN)
        else:
            decoded = _unpack_word_fields(packed)
        accum = tl.dot(activation, decoded, accum, out_dtype=tl.int32)

    tl.store(Raw + m[:, None] * N + n[None, :], accum, m[:, None] < M)


def launch_tiled_w4(signed_input, weight_packed, raw_dot, rows, columns, cube_tile,
                    pack_bits, m_group=1, *, word_vector=False):
    """Issue a packed projection, optionally sharing a B tile across more M rows."""
    block_m, block_n, block_k = cube_tile
    width = signed_input.shape[1]
    effective_m = block_m * m_group
    grid = (triton.cdiv(rows, effective_m), columns // block_n)
    return _cube_tiled_w4[grid](
        signed_input, weight_packed, raw_dot, rows, columns, width,
        effective_m, block_n, block_k, pack_bits, word_vector, multibuffer=False,
    )


@triton.jit
def _decode_tiled_w4(Packed, Scratch, N: tl.constexpr, K: tl.constexpr,
                     BN: tl.constexpr, BK: tl.constexpr, PACK_BITS: tl.constexpr,
                     WORD_BYTES: tl.constexpr):
    tile_k = tl.program_id(0)
    tile_n = tl.program_id(1)
    words_per_row: tl.constexpr = BN // (PACK_BITS // 4)
    words_per_tile: tl.constexpr = BK * words_per_row
    k = tl.arange(0, BK)
    packed_base = Packed + (tile_n * (K // BK) + tile_k) * words_per_tile
    words = tl.arange(0, words_per_row)
    packed = tl.load(packed_base + k[:, None] * words_per_row + words[None, :])
    if PACK_BITS == 8:
        decoded = _unpack_byte(packed)
    elif WORD_BYTES:
        decoded = _unpack_word_bytes(packed, BK, BN)
    else:
        decoded = _unpack_word_fields(packed)
    n = tile_n * BN + tl.arange(0, BN)
    tl.store(Scratch + (tile_k * BK + k[:, None]) * N + n[None, :], decoded)


def launch_unpack_tiled_w4(weight_packed, decoded_scratch, columns, cube_tile, pack_bits,
                           *, word_vector=False):
    """Decode each weight tile once into shared, temporary INT8 projection scratch."""
    _, block_n, block_k = cube_tile
    width = decoded_scratch.shape[0]
    grid = (width // block_k, columns // block_n)
    return _decode_tiled_w4[grid](
        weight_packed, decoded_scratch, columns, width, block_n, block_k, pack_bits,
        word_vector, multibuffer=False,
    )
