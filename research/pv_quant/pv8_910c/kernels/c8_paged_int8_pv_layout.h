#pragma once

namespace paged {
constexpr int Dim = 128;
constexpr int Heads = 16;
constexpr int KeyHeads = 2;
constexpr int QueryTokens = 8192;
constexpr int TileTokens = 64;
constexpr int TileRows = 2 * TileTokens;
constexpr int VectorRows = TileRows / 2;
constexpr int BandKeys = 512;
constexpr int PageKeys = 128;
constexpr int C8Keys = 512;
#ifndef PV8_SLOTS
#define PV8_SLOTS 3
#endif
constexpr int Slots = PV8_SLOTS;
static_assert(Slots >= 3 && Slots <= 7);
// Both modes contract INT8 Q/K on the Cube. Only Fixpipe output differs.
#ifdef PV8_WIDE_QK
using Score = __fp16;
constexpr int MaskOffset = 24 * 1024 * 1024;
#else
using Score = int8_t;
constexpr int MaskOffset = 24 * 1024 * 1024;
#endif
constexpr int ScoreBytes = TileRows * BandKeys * sizeof(Score);
constexpr int PvBytes = TileRows * Dim * sizeof(__fp16);
constexpr int SlotBytes = 2 * ScoreBytes + PvBytes;
constexpr int Sites = 24;
constexpr int WorkspaceBytes = Slots * Sites * SlotBytes;
static_assert(WorkspaceBytes + 8192 <= MaskOffset);
constexpr int BlockBytes = 32;
constexpr int ProbeBytes = TileRows * BlockBytes + 2 * 4 * BlockBytes;
constexpr int C1 = Dim / BlockBytes;

template <typename Pointer> struct View {
    Pointer allocated;
    Pointer aligned;
    int64_t offset;
    int64_t sizes[1];
    int64_t strides[1];
};

template <typename Pointer>
[aicore] __attribute__((always_inline)) Pointer address(View<Pointer> *view) {
    return view->aligned + view->offset;
}

    [aicore]
    __attribute__((always_inline)) __gm__ int8_t *slot(__gm__ int8_t *workspace, int core, int band) {
    return workspace + (core * Slots + band % Slots) * SlotBytes;
}

[aicore] __attribute__((always_inline)) int bounded_count(int left, int maximum) {
    return left < maximum ? left : maximum;
}
} // namespace paged
