#define PV8_WIDE_QK 1
#define PV8_OVERLAP 1
#define PV_ADVANCE 1
#pragma once
#ifndef PV_BLOCK_MAX
#define PV_BLOCK_MAX 0
#endif
#ifndef PV_BLOCK_SUM
#define PV_BLOCK_SUM 0
#endif
#ifndef PV_OFFSET
#define PV_OFFSET 0
#endif
#ifndef PV_BROADCAST
#define PV_BROADCAST 0
#endif
#ifndef PV_PAIR_DEN
#define PV_PAIR_DEN 0
#endif
#ifndef PV_ADVANCE
#define PV_ADVANCE 0
#endif
#ifndef PV_EDGE_DMA
#define PV_EDGE_DMA 1
#endif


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
// Both modes contract INT8 Q/K on the Cube. Only Fixpipe output differs.
#ifdef PV8_WIDE_QK
using Score = __fp16;

#else
using Score = int8_t;

#endif
constexpr int ScoreBytes = TileRows * BandKeys * sizeof(Score);
constexpr int PvBytes = TileRows * Dim * sizeof(__fp16);
// A protected page owns a full 128x512 array of half weights. Its
// score area may be overwritten by a different page in the mixed loop.
constexpr int ProbBytes = TileRows * BandKeys * sizeof(__fp16);
constexpr int ResultOffset = ScoreBytes + ProbBytes;
constexpr int SlotBytes = ResultOffset + PvBytes;
constexpr int MaskOffset = 24 * 1024 * 1024;
constexpr int ValueHalfOffset = 65 * 512 * KeyHeads * Dim;
#ifndef PV_RECENT
#define PV_RECENT 1
#endif
#ifndef PV_FIRST
#define PV_FIRST 1
#endif
static_assert(PV_RECENT >= 0 && PV_RECENT <= 3);
static_assert(PV_FIRST >= 0 && PV_FIRST <= 1);
[aicore] __attribute__((always_inline)) bool protect(int band, int visible) {
    return band < PV_FIRST || (band + PV_RECENT) * BandKeys >= visible;
}
constexpr int Sites = 24;
constexpr int WorkspaceBytes = 3 * Sites * SlotBytes;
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
    return workspace + (core * 3 + band % 3) * SlotBytes;
}

[aicore] __attribute__((always_inline)) int bounded_count(int left, int maximum) {
    return left < maximum ? left : maximum;
}
} // namespace paged
