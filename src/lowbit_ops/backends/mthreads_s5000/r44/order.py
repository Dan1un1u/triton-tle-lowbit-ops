"""Permutations of S5000 history CTAs, with no change to the per-query math."""
from itertools import product


def coord(order,x,y,z,tiles):
    if order=="mirrorq":
        return ((y//2) if (y&1) else tiles-1-y//2,8*z+x,z)
    assert order in ("stripe4","stripe13")
    width=int(order[6:])
    if tiles%width:
        return y,8*z+x,z
    band,pos=divmod(y+tiles*z,4*width)
    kv,j=divmod(pos,width)
    return tiles-1-band*width-j,kv*8+x,kv


def check():
    for tiles in (1,2,3,4,8,16,51,52,53,104,128):
        expect={(y,z*8+x,z) for x,y,z in product(range(8),range(tiles),range(4))}
        for order in ("mirrorq","stripe4","stripe13"):
            got={coord(order,x,y,z,tiles) for x,y,z in product(range(8),range(tiles),range(4))}
            assert got==expect


def schedule(mu,order):
    # Inherit argument handling, grid, and one-shot validity from the pinned
    # MUTLASS scheduler. Only remap independent blocks of the same batch.
    assert order in ("mirrorq","stripe4","stripe13")
    check()
    old="using Scheduler = kernel::FmhaIndividualTileScheduler<true>;"
    assert mu.count(old)==1
    body="""
using RawScheduler = kernel::FmhaIndividualTileScheduler<true>;
struct Scheduler : RawScheduler {
  MUTLASS_DEVICE Scheduler(Params const& p) : RawScheduler(p) {}
  MUTLASS_DEVICE auto get_work_tile_coord() {
    auto result = RawScheduler::get_work_tile_coord();
    const int n = int(this->params.grid.y);
    const int y = int(blockIdx.y);
    // REMAP
    return result;
  }
};"""
    if order=="mirrorq":
        custom="""get<0>(result) = (y & 1) ? (y >> 1) : n - 1 - (y >> 1);"""
    else:
        custom="""constexpr int W = WIDTH;
    if (n % W == 0 && this->params.kv_heads == 4) {
      const int linear = get<2>(result) * n + y;
      const int band = linear / (4*W);
      const int kv = (linear / W) & 3;
      get<0>(result) = n - 1 - (band * W + linear % W);
      get<1>(result) = kv * int(this->params.grid.x) + int(blockIdx.x);
      get<2>(result) = kv;
    }""".replace("WIDTH",order[6:])
    return mu.replace(old,body.replace("// REMAP",custom))


if __name__=="__main__":
    check()
    print("query/head mapping verified")
