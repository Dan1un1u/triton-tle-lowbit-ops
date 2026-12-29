// M172. Use the actual S296 activation helper, including both power-of-two
// scalings and BF16 rounding. Keep the producer probe out of the control ELF.
#include <hip/hip_runtime.h>
#include <stdint.h>
namespace product_math {
#define tail ffn_product_unused_tail
#define tail_grid ffn_product_unused_grid
#include "down_tail.hip"
#undef tail_grid
#undef tail
}
#define FFN_GLU_WRITER 1
#define ffn_rank ffn_product
#include "ffn_rank.hip"
