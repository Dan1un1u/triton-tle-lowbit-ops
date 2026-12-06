#include <musa_runtime.h>
#include <cstdint>
#include <musa_burst.h>
#include "vendor/experimental/fmha/collective/fmha_common.hpp"

#ifndef FLAGOS_PACK_STORE
#define FLAGOS_PACK_STORE 0
#endif

#include "mute/tensor.hpp"
#include "mutlass/mutlass.h"
#include "mutlass/device_kernel.h"
#include "mutlass/gemm/collective/collective_builder.hpp"
#include "mutlass/gemm/kernel/gemm_universal.hpp"
#include "mutlass/epilogue/dispatch_policy.hpp"
#include "mutlass/layout/matrix.h"
#include "mutlass/numeric_conversion.h"
#include "mutlass/util/packed_stride.hpp"

using namespace mute;
using BF16 = mutlass::bfloat16_t;
using Row = mutlass::layout::RowMajor;
using Col = mutlass::layout::ColumnMajor;
using StrideOutput = mutlass::gemm::TagToStrideC_t<Row>;

struct W8A8Writeback {
  using StrideC = StrideOutput;
  using StrideD = StrideOutput;
  using ElementC = BF16;
  using ElementD = BF16;
  static constexpr int NumBarriers = 0;
  struct SharedStorage {};

  struct Arguments {
    const float* row_scale;
    const float* col_scale;
    BF16* output;
    StrideD stride;
  };
  using Params = Arguments;
  Params params;

  MUTLASS_HOST_DEVICE W8A8Writeback(Params const& p) : params(p) {}

  template<class Shape>
  static bool can_implement(Shape const&, Arguments const&) { return true; }
  template<class Shape>
  static Params to_underlying_arguments(Shape const&, Arguments const& a, void*) { return a; }

  template<bool CheckRows = true,class Shape,class Tile,class TileCoord,class Engine,class Layout,class MMA,class Residue>
  MUTLASS_DEVICE void operator()(
      Shape shape, Tile tile, TileCoord block, Tensor<Engine,Layout> const& acc,
      MMA mma, Residue residue, int thread, char*) const
  {
    const int m0 = get<0>(block);
    const int n0 = get<1>(block);
    const int n = get<1>(shape);
    auto coords = mma.get_thread_slice(thread).partition_C(make_identity_tensor(take<0,2>(tile)));
    using mutlass::fmha::collective::layout_acc_mn;
    auto sum = make_tensor(acc.data(), layout_acc_mn(mma, acc.layout()));
    auto indices = make_tensor(coords.data(), layout_acc_mn(mma, coords.layout()));
    constexpr int rows = decltype(size<0>(sum))::value;
    constexpr int cols = decltype(size<1>(sum))::value;
    float w_scales[cols];
    MUTLASS_PRAGMA_UNROLL
    for (int j = 0; j < cols; ++j) {
      const int col = get<1>(indices(0,j));
      // The grouped entry requires complete column tiles.
      w_scales[j] = params.col_scale[col];
    }

    const auto cvt = mutlass::NumericConverter<BF16,float,mutlass::FloatRoundStyle::round_to_nearest>{};
    MUTLASS_PRAGMA_UNROLL
    for (int i=0; i < rows; ++i) {
      const int row = get<0>(indices(i,0));
      if constexpr (CheckRows) {
        if (row >= get<0>(residue)) continue;
      }
      const float row_scale = params.row_scale[row];
      BF16* dest = params.output+(m0+row)*n+n0;
#if defined(FLAGOS_VECTOR_EPILOGUE) && defined(__MUSA_ARCH__)
      static_assert(cols % 4 == 0);
      auto convert = mutlass::NumericArrayConverter<BF16,float,4,mutlass::FloatRoundStyle::round_to_nearest>{};
      MUTLASS_PRAGMA_UNROLL
      for (int j=0; j<cols; j+=4) {
        const float4 accumulator = make_float4(float(sum(i,j)),float(sum(i,j+1)),float(sum(i,j+2)),float(sum(i,j+3)));
        const float4 weight = make_float4(w_scales[j],w_scales[j+1],w_scales[j+2],w_scales[j+3]);
        const float4 output = ::mul(::mul(row_scale,accumulator),weight);
        const mutlass::Array<float,4> lanes{output.x,output.y,output.z,output.w};
        const auto low = convert(lanes);
#if defined(FLAGOS_PACK_VECTOR_OUT)
        const int c0 = get<1>(indices(i,j));
        const int c1 = get<1>(indices(i,j+1));
        const int c2 = get<1>(indices(i,j+2));
        const int c3 = get<1>(indices(i,j+3));
#if FLAGOS_PACK_VECTOR_OUT == 8
        if (((n0+c0)&3)==0 && c1==c0+1 && c2==c0+2 && c3==c0+3) {
          const uint64_t bits = uint64_t(static_cast<BF16>(low[0]).raw()) | (uint64_t(static_cast<BF16>(low[1]).raw()) << 16) |
                                (uint64_t(static_cast<BF16>(low[2]).raw()) << 32) | (uint64_t(static_cast<BF16>(low[3]).raw()) << 48);
          *reinterpret_cast<uint64_t*>(dest+c0) = bits;
          continue;
        }
#endif
        if (((n0+c0)&1)==0 && c1==c0+1) {
          *reinterpret_cast<uint32_t*>(dest+c0) = uint32_t(static_cast<BF16>(low[0]).raw()) | (uint32_t(static_cast<BF16>(low[1]).raw()) << 16);
        } else {
          dest[c0]=low[0];
          dest[c1]=low[1];
        }
        if (((n0+c2)&1)==0 && c3==c2+1) {
          *reinterpret_cast<uint32_t*>(dest+c2) = uint32_t(static_cast<BF16>(low[2]).raw()) | (uint32_t(static_cast<BF16>(low[3]).raw()) << 16);
        } else {
          dest[c2]=low[2];
          dest[c3]=low[3];
        }
#else
        MUTLASS_PRAGMA_UNROLL
        for (int p=0;p<4;++p) {
          const int c = get<1>(indices(i,j+p));
          dest[c] = low[p];
        }
#endif
      }
#else
      MUTLASS_PRAGMA_UNROLL
      for (int j=0; j<cols; j+=FLAGOS_PACK_STORE ? 2 : 1) {
        const int a = get<1>(indices(i,j));
        const BF16 lo = cvt((float(sum(i,j))*row_scale)*w_scales[j]);
        if constexpr (FLAGOS_PACK_STORE && cols % 2 == 0) {
          const int b = get<1>(indices(i,j+1));
          const BF16 hi = cvt((float(sum(i,j+1))*row_scale)*w_scales[j+1]);
          if (b == a+1 && b < get<1>(residue) && ((n0+a)&1) == 0) {
            reinterpret_cast<uint32_t*>(dest+a)[0] = uint32_t(lo.raw()) | (uint32_t(hi.raw())<<16);
          } else {
            if (a < get<1>(residue)) dest[a] = lo;
            if (b < get<1>(residue)) dest[b] = hi;
          }
        } else {
#if defined(FLAGOS_FULL_TILE_EPILOGUE)
          dest[a] = lo;
#else
          if (a < get<1>(residue)) dest[a] = lo;
#endif
        }
      }
#endif
    }
  }
};

#ifndef FLAGOS_TILE_M
#define FLAGOS_TILE_M 256
#endif
#ifndef FLAGOS_TILE_N
#define FLAGOS_TILE_N 256
#endif
#ifndef FLAGOS_TILE_K
#define FLAGOS_TILE_K 64
#endif
#ifndef FLAGOS_GEMM_STAGES
#define FLAGOS_GEMM_STAGES 3
#endif

using TileShape = Shape<Int<FLAGOS_TILE_M>,Int<FLAGOS_TILE_N>,Int<FLAGOS_TILE_K>>;
using Main = typename mutlass::gemm::collective::CollectiveBuilder<
    mutlass::arch::Mp31, mutlass::arch::OpClassTensorOp, int8_t, Row, 16, int8_t, Col, 16,
    int32_t, TileShape, Shape<_1,_1,_1>, mutlass::gemm::collective::StageCount<FLAGOS_GEMM_STAGES>,
    mutlass::gemm::KernelTmeWarpSpecialized>::CollectiveOp;
using Kernel = mutlass::gemm::kernel::GemmUniversal<
    Shape<int,int,int>, Main, W8A8Writeback, mutlass::gemm::PersistentScheduler>;


struct GroupedProjection {
  static constexpr uint32_t MaxThreadsPerBlock = Kernel::MaxThreadsPerBlock;
  static constexpr uint32_t MinBlocksPerMultiprocessor = Kernel::MinBlocksPerMultiprocessor;
  static constexpr int SmemAlignmentBytes = Kernel::SmemAlignmentBytes;
  static constexpr int RowScaleStages = 2;
  static constexpr int SharedStorageSize =
      Kernel::SharedStorageSize + RowScaleStages * (FLAGOS_TILE_M + FLAGOS_TILE_N) * sizeof(float);

  struct Params {
    Main::Params mainloop;
    const int* row_ends;
    const int* tile_ends;
    const int* tile_experts;
    const float* row_scale;
    const float* weight_scale;
    BF16* output;
    int rows, columns, inner, experts;
  };

  MUTLASS_DEVICE void operator()(Params const& p, char* smem) {
    auto const problem = make_shape(p.rows,p.columns * p.experts,p.inner,Int<1>{});
    auto const tile = TileShape{};
    static constexpr int BM = FLAGOS_TILE_M;
    static constexpr int BN = FLAGOS_TILE_N;
    using DataPipeline = Kernel::MainloopPipelineData;
    using SequencePipeline = Kernel::MainloopPipelineSequence;
    using PipeState = Kernel::PipelineState;
    using TiledMma = Kernel::TiledMma;

    int const squad = mutlass::canonical_warp_squad_idx();
    mutlass::arch::allocate_async_barriers(Kernel::NumBarriers);
    typename DataPipeline::Params data_params;
    data_params.transaction_bytes = Main::TmeTransactionBytesMK + Main::TmeTransactionBytesNK;
    data_params.num_consumers = Kernel::NumTCEWarps;
    data_params.num_producers = 1;
    DataPipeline data_pipeline(data_params);
    typename SequencePipeline::Params sequence_params;
    sequence_params.group_size = mutlass::NumWarpsPerWarpSquad;
    sequence_params.group_id = squad - 1;
    SequencePipeline sequence(sequence_params, FLAGOS_GEMM_STAGES * 2);

    PipeState reader;
    PipeState writer = mutlass::make_producer_start_state<DataPipeline>();
    Main mainloop;
    auto const inputs = mainloop.load_init(problem,p.mainloop);
    auto const gA = get<0>(inputs);
    auto const gB = get<1>(inputs);
    int const k_tiles = size<3>(gA);
    int const columns = p.columns / BN;
    int const work = p.tile_ends[p.experts - 1] * columns;
    __syncthreads();

    constexpr int row_group = 4;
    int scale_stage = 0;
    auto* row_scales = reinterpret_cast<float*>(smem + Kernel::SharedStorageSize);
    float* col_scales = row_scales + RowScaleStages * BM;
    static_assert(BN % (4 * mutlass::NumThreadsPerWarp) == 0);
    MUTLASS_PRAGMA_NO_UNROLL
    for (int pid = blockIdx.x; pid < work; pid += gridDim.x, scale_stage ^= 1) {
#if defined(__MUSA_ARCH__) && (__MUSA_ARCH__ >= 310)
      __musa_loop_transparent_outermost();
#endif
      int const expert = p.tile_experts[pid / columns];
      int const first_tile = expert > 0 ? p.tile_ends[expert - 1] : 0;
      int const begin = expert > 0 ? p.row_ends[expert - 1] : 0;
      int const end = p.row_ends[expert];
      int const local = pid - first_tile * columns;
      int const first_row = local / (row_group * columns) * row_group;
      int const group_size = min(row_group, p.tile_ends[expert] - first_tile - first_row);
      int const in_group = local % (row_group * columns);
      int const row0 = begin + (first_row + in_group % group_size) * BM;
      int const col0 = (in_group / group_size) * BN;
      int const weight_tile = (expert * p.columns + col0) / BN;

      float* staged_scale = row_scales + scale_stage * BM;
      float* staged_column = col_scales + scale_stage * BN;
      if (squad == 0) {
        // Order the row scales before this tile's first TME transaction.
        // The producer can be at most a few K stages ahead of the consumers.
        if (threadIdx.x < mutlass::NumThreadsPerWarp) {
          MUTLASS_PRAGMA_UNROLL
          for (int off = 0; off < BM; off += mutlass::NumThreadsPerWarp) {
            const int row = off + threadIdx.x;
            staged_scale[row] = row0 + row < end ? p.row_scale[row0 + row] : 0.0f;
          }
          const auto* source_scale = reinterpret_cast<const float4*>(p.weight_scale + expert * p.columns + col0);
          auto* target_scale = reinterpret_cast<float4*>(staged_column);
          MUTLASS_PRAGMA_UNROLL
          for (int off = 0; off < BN/4; off += mutlass::NumThreadsPerWarp) {
            target_scale[off + threadIdx.x] = source_scale[off + threadIdx.x];
          }
          __syncwarp();
        }
        // The TME descriptor still spans the original activation allocation.
        // Rebase its row coordinate so an expert can begin at any token row.
        auto const row_offset = gA.layout()(row0 % BM,0,row0 / BM,0,0);
        auto const a_at_row = make_tensor(gA.data() + row_offset, gA.layout());
        auto const coord = make_coord(0,weight_tile,_,0);
        auto k_iter = mute::make_coord_iterator(shape<3>(gB));
        mainloop.load(make_tuple(a_at_row,gB),coord,k_iter,k_tiles,smem,p.mainloop,data_pipeline,writer);
      } else {
        TiledMma mma;
        auto acc = partition_fragment_C(mma,take<0,2>(tile));
        auto const coord = make_coord(0,weight_tile,_,0);
        mainloop.mma(inputs,coord,acc,k_tiles,int(threadIdx.x),
                     smem,data_pipeline,sequence,reader);

        W8A8Writeback output({staged_scale, staged_column, p.output, {}});
        auto const shape = make_shape(p.rows,p.columns,p.inner);
        auto const coord_c = make_coord(row0,col0);
        auto const residue = make_tuple(end-row0,Int<BN>{},Int<0>{});
        if (end - row0 >= BM) {
          output.template operator()<false>(shape,tile,coord_c,acc,mma,residue,int(threadIdx.x),smem);
        } else {
          output.template operator()<true>(shape,tile,coord_c,acc,mma,residue,int(threadIdx.x),smem);
        }
      }
    }
  }

};

extern "C" int flagos_grouped_projection(
    const int8_t* activation, const int8_t* weight,
    const float* act_scale, const float* weight_scale, BF16* out,
    const int* row_ends, const int* tile_ends, const int* tile_experts,
    int rows, int columns, int inner, int experts, int blocks, musaStream_t stream)
{
    if (rows <= 0 || columns != 2048 || inner != 768 || experts != 128 || blocks <= 0 ||
        inner/FLAGOS_TILE_K <= FLAGOS_GEMM_STAGES || columns % FLAGOS_TILE_N ||
        inner % FLAGOS_TILE_K) return int(musaErrorInvalidValue);
    auto a_stride = mutlass::make_mute_packed_stride(Main::StrideA{},make_shape(rows,inner,1));
    auto w_stride = mutlass::make_mute_packed_stride(Main::StrideB{},make_shape(columns*experts,inner,1));
    auto tme = Main::to_underlying_arguments(make_shape(rows,columns*experts,inner),
                                            {activation,a_stride,weight,w_stride},nullptr);
    GroupedProjection::Params params{tme,row_ends,tile_ends,tile_experts,act_scale,weight_scale,out,
                                     rows,columns,inner,experts};
    mutlass::device_kernel<GroupedProjection><<<blocks,GroupedProjection::MaxThreadsPerBlock,
                 GroupedProjection::SharedStorageSize,stream>>>(params);
    return int(musaGetLastError());
}

extern "C" int flagos_grouped_resources(int* vals) {
    musaFuncAttributes attrs{};
    auto status = musaFuncGetAttributes(&attrs,reinterpret_cast<const void*>(mutlass::device_kernel<GroupedProjection>));
    vals[0]=attrs.numRegs;
    vals[1]=attrs.localSizeBytes;
    vals[2]=attrs.sharedSizeBytes;
    vals[3]=GroupedProjection::SharedStorageSize;
    vals[4]=GroupedProjection::MaxThreadsPerBlock;
    return int(status);
}

