#ifndef MAT2_KERNELS_EW_KERNEL_H
#define MAT2_KERNELS_EW_KERNEL_H

#include "internal.h"
#include "runtime/parallel.h"
#include <stddef.h>
#include <stdint.h>
#include <string.h>

// Elementwise ops are memory-bandwidth bound. With the spin-assisted shared
// thread pool (sub-microsecond wakeup), threading becomes profitable starting
// around 512K elements (~6 MB total traffic).
#ifndef MAT2_ELEMENTWISE_THREAD_MIN_WORK
#define MAT2_ELEMENTWISE_THREAD_MIN_WORK (1u << 19)
#endif

// Callback-based matrix initialization incurs per-element indirect call cost,
// so threading pays off earlier than pure memory-bound elementwise ops.
#ifndef MAT2_INIT_THREAD_MIN_WORK
#define MAT2_INIT_THREAD_MIN_WORK (1u << 16)
#endif

// Callback-based elementwise mapping incurs per-element indirect call cost,
// so threading pays off earlier than pure memory-bound elementwise ops.
#ifndef MAT2_MAP_THREAD_MIN_WORK
#define MAT2_MAP_THREAD_MIN_WORK (1u << 16)
#endif

// Block-level SIMD mapping callbacks typically perform non-trivial math over
// contiguous vectors (e.g. exp, GELU, SiLU), so threading pays off around 64K
// elements.
#ifndef MAT2_MAP_BLOCK_THREAD_MIN_WORK
#define MAT2_MAP_BLOCK_THREAD_MIN_WORK (1u << 16)
#endif

// Staging tile length (in floats) for strided / col-broadcast block maps.
#define MAT2_MAP_BLOCK_STAGE_LEN 256u

// Maximum `n` passed in a single MatBlockFn / MatBlock2Fn invocation.
#define MAT2_MAP_BLOCK_MAX_CALL (1u << 28)

// Cache-line-safe alignment unit (64 floats = 256 B) for parallel 1-D packed
// block-map partitioning (2x 128B Apple Silicon / 4x 64B x86-64 cache lines).
#define MAT2_MAP_BLOCK_PAR_ALIGN 64u

// Contiguous 1D SIMD row kernels shared across Mat2, Mat3, and MatN.
// When `use_nt` is non-zero, aligned stretches bypass cache write-allocation
// (RFO) via non-temporal stores (`stnp` on AArch64, `vmovntps` + `sfence` on
// AVX2).
void mat2EwAddContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt);

void mat2EwAddInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride);

void mat2EwSubContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt);

void mat2EwSubInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride);

void mat2EwMulContiguous(float *restrict c, const float *restrict a,
                         const float *restrict b, uint32_t N, uint32_t m0,
                         uint32_t m1, uint32_t c_row_stride,
                         uint32_t a_row_stride, uint32_t b_row_stride,
                         int use_nt);

void mat2EwMulInPlaceContiguous(float *restrict a, const float *restrict b,
                                uint32_t N, uint32_t m0, uint32_t m1,
                                uint32_t a_row_stride, uint32_t b_row_stride);

void mat2EwAxpyContiguous(float *restrict y, const float *restrict x,
                          float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t y_row_stride, uint32_t x_row_stride);

void mat2EwScaleContiguous(float *restrict c, const float *restrict d,
                           float beta, uint32_t N, uint32_t m0, uint32_t m1,
                           uint32_t c_row_stride, uint32_t d_row_stride,
                           int use_nt);

void mat2EwScaleInPlaceContiguous(float *c, float beta, uint32_t N, uint32_t m0,
                                  uint32_t m1, uint32_t c_row_stride);

void mat2EwFillContiguous(float *c, float value, uint32_t N, uint32_t m0,
                          uint32_t m1, uint32_t c_row_stride, int use_nt);

void mat2EwCopyNtContiguous(float *restrict dst, const float *restrict src,
                            uint32_t N, uint32_t m0, uint32_t m1,
                            uint32_t dst_row_stride, uint32_t src_row_stride);

// Contiguous 1-D SIMD row kernels for column (`[M, 1]`) and scalar (`[1, 1]`,
// `s_rs == 0`) broadcasting shared across Mat2 and Mat3.
void mat2EwAddColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int use_nt);

void mat2EwSubColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int reverse, int use_nt);

void mat2EwMulColContiguous(float *restrict c, const float *restrict v,
                            const float *restrict s, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t v_rs,
                            uint32_t s_rs, int use_nt);

void mat2EwAddInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs);

void mat2EwSubInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs);

void mat2EwMulInPlaceColContiguous(float *restrict a, const float *restrict s,
                                   uint32_t N, uint32_t m0, uint32_t m1,
                                   uint32_t a_rs, uint32_t s_rs);

void mat2EwAxpyColContiguous(float *restrict y, const float *restrict x,
                             float alpha, uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t y_rs, uint32_t x_rs);

// op: 0 = add, 1 = sub, 2 = mul.
void mat2EwBinaryColColContiguous(float *restrict c, const float *restrict a,
                                  const float *restrict b, uint32_t N,
                                  uint32_t m0, uint32_t m1, uint32_t c_rs,
                                  uint32_t a_rs, uint32_t b_rs, int op,
                                  int use_nt);

// Contiguous 1-D and row-streaming 2-D SIMD reduction kernels shared across
// Mat2 and Mat3.

// High-precision sum of `count` contiguous floats (blocked SIMD accumulation
// reduced into double with non-finite/overflow guard). Returns 0.0 when
// count == 0.
double mat2EwSum1D(const float *x, size_t count);

// NaN-propagating maximum of `count` contiguous floats (requires count > 0).
float mat2EwMax1D(const float *x, size_t count);

// Index of the maximum element in `x[0..count-1]` (requires count > 0).
// Ties return the smallest index; any NaN returns the index of the first NaN.
uint32_t mat2EwArgmax1D(const float *x, uint32_t count);

// Row-streaming column-wise reductions over rows [m0, m1) of a contiguous-row
// strip (`width` floats wide, row stride `src_row_stride`).
// - `mat2EwColSumContiguous`: adds each row into `double acc[0..width-1]`.
// - `mat2EwColMaxContiguous`: updates `float best[0..width-1]`
// (NaN-propagating).
// - `mat2EwColArgmaxContiguous`: updates `(best[j], idx[j])` with row index `i`
//   (ties keep smaller index; first NaN wins).
void mat2EwColSumContiguous(double *restrict acc, const float *restrict src,
                            uint32_t width, uint32_t m0, uint32_t m1,
                            uint32_t src_row_stride);

void mat2EwColMaxContiguous(float *restrict best, const float *restrict src,
                            uint32_t width, uint32_t m0, uint32_t m1,
                            uint32_t src_row_stride);

void mat2EwColArgmaxContiguous(float *restrict best, uint32_t *restrict idx,
                               const float *restrict src, uint32_t width,
                               uint32_t m0, uint32_t m1,
                               uint32_t src_row_stride);

// Column strip width for zero-allocation stack-resident row-streaming axis-0
// reductions (1024 doubles = 8 KB, fits comfortably in L1d and thread stacks).
#define MAT2_REDUCE_COL_TILE 1024u

// Maximum fixed slot count for deterministic multi-threaded full reductions.
#define MAT2_REDUCE_MAX_SLOTS 256u

// Tile size (in floats) for blocked 2-D transpose and in-place square
// transpose. Matches 128B Apple Silicon cache lines (2 x 64B on x86-64 /
// Neoverse) and aligns with `copyMat{2,3}Disjoint`'s `min_chunk = 32`.
#define MAT2_TRANSPOSE_TILE 32u

// Element-count threshold (4M floats = 16 MB/buf) above which disjoint 2-D
// transpose enables cache-line-aligned non-temporal stores. Two-buffer strided
// transpose (src + dst = 32 MB) already evicts L2/L3 at 16 MB/buf and triggers
// write-allocate (RFO) DRAM traffic, whereas 1-D streaming ops below stay at
// 32 MB/buf.
#ifndef MAT2_TRANSPOSE_NT_MIN_WORK
#define MAT2_TRANSPOSE_NT_MIN_WORK (1u << 22)
#endif

// Element-count threshold (8M floats = 32 MB/buf) above which pure-write 1-D
// elementwise ops (add, scale, fill, clear) use non-temporal stores, staying
// above Apple Silicon 16 MB P-L2 and x86-64 32 MB L3.
#ifndef MAT2_EW_NT_MIN_WORK
#define MAT2_EW_NT_MIN_WORK (1u << 23)
#endif

// Minimum per-slice element count for non-packed 3-D pure-write kernels to
// enable NT stores. Prevents tiny-slice broadcast or padded-batch tensors
// (e.g. [16384, 8, 8]) from repeatedly paying alignment peeling and x86
// `_mm_sfence()` per slice; packed 3-D tensors flatten across batches and are
// not subject to this floor.
#ifndef MAT2_EW_SLICE_NT_MIN_ELEMS
#define MAT2_EW_SLICE_NT_MIN_ELEMS 4096u
#endif

// Element-count threshold for contiguous copy NT stores. Disabled on Apple
// platforms by default to preserve libsystem's tuned `memcpy`.
#ifndef MAT2_EW_COPY_NT_MIN_WORK
#if defined(__APPLE__)
#define MAT2_EW_COPY_NT_MIN_WORK UINT64_MAX
#else
#define MAT2_EW_COPY_NT_MIN_WORK MAT2_EW_NT_MIN_WORK
#endif
#endif

// Unified NT store gate for 1-D pure-write elementwise kernels. On ARM64 NEON,
// single-threaded runs keep regular stores so subsequent single-core reads
// benefit from cache residency; multi-threaded runs and x86-64 bypass RFO.
static inline int mat2EwShouldUseNt(uint64_t total_elems, uint64_t min_elems) {
  if (min_elems == UINT64_MAX || total_elems < min_elems)
    return 0;
#if MAT2_HAVE_NEON
  if (mat2ActiveThreads() <= 1u)
    return 0;
#endif
  return 1;
}

// Disjoint 2-D transpose copy for rows [m0, m1) x cols [0, N) when either
// (dst_col_stride == 1 && src_row_stride == 1) or
// (dst_row_stride == 1 && src_col_stride == 1); falls back to strided copy
// otherwise. When `use_nt` is non-zero, aligned full tiles use non-temporal
// stores to bypass cache write-allocation. Preserves exact IEEE-754 bit
// patterns.
void mat2EwCopyTransposed(float *restrict dst, const float *restrict src,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t dst_row_stride, uint32_t dst_col_stride,
                          uint32_t src_row_stride, uint32_t src_col_stride,
                          int use_nt);

// In-place transpose of a contiguous (col_stride == 1) square N x N matrix `p`
// with row stride `rs`, processing tile-row `br` (diagonal tile (br, br) and
// upper/lower off-diagonal pairs (br, bc) <-> (bc, br) for bc > br).
// Memory accesses for distinct `br` values are strictly disjoint.
void mat2EwTransposeSquareInPlaceBlockRow(float *p, uint32_t N, uint32_t rs,
                                          uint32_t br);

#if MAT2_HAVE_AVX2_RUNTIME
void mat2EwAddAvx2(float *restrict c, const float *restrict a,
                   const float *restrict b, uint32_t N, uint32_t m0,
                   uint32_t m1, uint32_t c_row_stride, uint32_t a_row_stride,
                   uint32_t b_row_stride, int use_nt);
void mat2EwAddInPlaceAvx2(float *restrict a, const float *restrict b,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t a_row_stride, uint32_t b_row_stride);
void mat2EwSubAvx2(float *restrict c, const float *restrict a,
                   const float *restrict b, uint32_t N, uint32_t m0,
                   uint32_t m1, uint32_t c_row_stride, uint32_t a_row_stride,
                   uint32_t b_row_stride, int use_nt);
void mat2EwSubInPlaceAvx2(float *restrict a, const float *restrict b,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t a_row_stride, uint32_t b_row_stride);
void mat2EwMulAvx2(float *restrict c, const float *restrict a,
                   const float *restrict b, uint32_t N, uint32_t m0,
                   uint32_t m1, uint32_t c_row_stride, uint32_t a_row_stride,
                   uint32_t b_row_stride, int use_nt);
void mat2EwMulInPlaceAvx2(float *restrict a, const float *restrict b,
                          uint32_t N, uint32_t m0, uint32_t m1,
                          uint32_t a_row_stride, uint32_t b_row_stride);
void mat2EwAxpyAvx2(float *restrict y, const float *restrict x, float alpha,
                    uint32_t N, uint32_t m0, uint32_t m1, uint32_t y_row_stride,
                    uint32_t x_row_stride);
void mat2EwScaleAvx2(float *restrict c, const float *restrict d, float beta,
                     uint32_t N, uint32_t m0, uint32_t m1,
                     uint32_t c_row_stride, uint32_t d_row_stride, int use_nt);
void mat2EwScaleInPlaceAvx2(float *c, float beta, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_row_stride);
void mat2EwFillAvx2(float *c, float value, uint32_t N, uint32_t m0, uint32_t m1,
                    uint32_t c_row_stride, int use_nt);
void mat2EwCopyNtAvx2(float *restrict dst, const float *restrict src,
                      uint32_t N, uint32_t m0, uint32_t m1,
                      uint32_t dst_row_stride, uint32_t src_row_stride);
void mat2EwAddColAvx2(float *restrict c, const float *restrict v,
                      const float *restrict s, uint32_t N, uint32_t m0,
                      uint32_t m1, uint32_t c_rs, uint32_t v_rs, uint32_t s_rs,
                      int use_nt);
void mat2EwSubColAvx2(float *restrict c, const float *restrict v,
                      const float *restrict s, uint32_t N, uint32_t m0,
                      uint32_t m1, uint32_t c_rs, uint32_t v_rs, uint32_t s_rs,
                      int reverse, int use_nt);
void mat2EwMulColAvx2(float *restrict c, const float *restrict v,
                      const float *restrict s, uint32_t N, uint32_t m0,
                      uint32_t m1, uint32_t c_rs, uint32_t v_rs, uint32_t s_rs,
                      int use_nt);
void mat2EwAddInPlaceColAvx2(float *restrict a, const float *restrict s,
                             uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t a_rs, uint32_t s_rs);
void mat2EwSubInPlaceColAvx2(float *restrict a, const float *restrict s,
                             uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t a_rs, uint32_t s_rs);
void mat2EwMulInPlaceColAvx2(float *restrict a, const float *restrict s,
                             uint32_t N, uint32_t m0, uint32_t m1,
                             uint32_t a_rs, uint32_t s_rs);
void mat2EwAxpyColAvx2(float *restrict y, const float *restrict x, float alpha,
                       uint32_t N, uint32_t m0, uint32_t m1, uint32_t y_rs,
                       uint32_t x_rs);
void mat2EwBinaryColColAvx2(float *restrict c, const float *restrict a,
                            const float *restrict b, uint32_t N, uint32_t m0,
                            uint32_t m1, uint32_t c_rs, uint32_t a_rs,
                            uint32_t b_rs, int op, int use_nt);
void mat2EwCopyTransposedAvx2(float *restrict dst, const float *restrict src,
                              uint32_t N, uint32_t m0, uint32_t m1,
                              uint32_t dst_row_stride, uint32_t dst_col_stride,
                              uint32_t src_row_stride, uint32_t src_col_stride,
                              int use_nt);
void mat2EwTransposeSquareInPlaceBlockRowAvx2(float *p, uint32_t N, uint32_t rs,
                                              uint32_t br);
double mat2EwSum1DAvx2(const float *x, size_t count);
float mat2EwMax1DAvx2(const float *x, size_t count);
uint32_t mat2EwArgmax1DAvx2(const float *x, uint32_t count);
void mat2EwColSumAvx2(double *restrict acc, const float *restrict src,
                      uint32_t width, uint32_t m0, uint32_t m1,
                      uint32_t src_row_stride);
void mat2EwColMaxAvx2(float *restrict best, const float *restrict src,
                      uint32_t width, uint32_t m0, uint32_t m1,
                      uint32_t src_row_stride);
void mat2EwColArgmaxAvx2(float *restrict best, uint32_t *restrict idx,
                         const float *restrict src, uint32_t width, uint32_t m0,
                         uint32_t m1, uint32_t src_row_stride);
#endif

// Generic strided / clear row helpers shared across Mat2, Mat3, and MatN.
static inline void
mat2EwAddStrided(float *c, const float *a, const float *b, uint32_t N,
                 uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                 uint32_t c_col_stride, uint32_t a_row_stride,
                 uint32_t a_col_stride, uint32_t b_row_stride,
                 uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] =
          ar[(size_t)j * a_col_stride] + br[(size_t)j * b_col_stride];
  }
}

static inline void mat2EwAddInPlaceStrided(float *a, const float *b, uint32_t N,
                                           uint32_t m0, uint32_t m1,
                                           uint32_t a_row_stride,
                                           uint32_t a_col_stride,
                                           uint32_t b_row_stride,
                                           uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[(size_t)j * a_col_stride] += br[(size_t)j * b_col_stride];
  }
}

static inline void
mat2EwSubStrided(float *c, const float *a, const float *b, uint32_t N,
                 uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                 uint32_t c_col_stride, uint32_t a_row_stride,
                 uint32_t a_col_stride, uint32_t b_row_stride,
                 uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] =
          ar[(size_t)j * a_col_stride] - br[(size_t)j * b_col_stride];
  }
}

static inline void mat2EwSubInPlaceStrided(float *a, const float *b, uint32_t N,
                                           uint32_t m0, uint32_t m1,
                                           uint32_t a_row_stride,
                                           uint32_t a_col_stride,
                                           uint32_t b_row_stride,
                                           uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[(size_t)j * a_col_stride] -= br[(size_t)j * b_col_stride];
  }
}

static inline void
mat2EwMulStrided(float *c, const float *a, const float *b, uint32_t N,
                 uint32_t m0, uint32_t m1, uint32_t c_row_stride,
                 uint32_t c_col_stride, uint32_t a_row_stride,
                 uint32_t a_col_stride, uint32_t b_row_stride,
                 uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    const float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] =
          ar[(size_t)j * a_col_stride] * br[(size_t)j * b_col_stride];
  }
}

static inline void mat2EwMulInPlaceStrided(float *a, const float *b, uint32_t N,
                                           uint32_t m0, uint32_t m1,
                                           uint32_t a_row_stride,
                                           uint32_t a_col_stride,
                                           uint32_t b_row_stride,
                                           uint32_t b_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *ar = a + (size_t)i * a_row_stride;
    const float *br = b + (size_t)i * b_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      ar[(size_t)j * a_col_stride] *= br[(size_t)j * b_col_stride];
  }
}

static inline void mat2EwAxpyStrided(float *y, const float *x, float alpha,
                                     uint32_t N, uint32_t m0, uint32_t m1,
                                     uint32_t y_row_stride,
                                     uint32_t y_col_stride,
                                     uint32_t x_row_stride,
                                     uint32_t x_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *yr = y + (size_t)i * y_row_stride;
    const float *xr = x + (size_t)i * x_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      yr[(size_t)j * y_col_stride] += alpha * xr[(size_t)j * x_col_stride];
  }
}

static inline void mat2EwScaleStrided(float *c, const float *d, float beta,
                                      uint32_t N, uint32_t m0, uint32_t m1,
                                      uint32_t c_row_stride,
                                      uint32_t c_col_stride,
                                      uint32_t d_row_stride,
                                      uint32_t d_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    const float *dr = d + (size_t)i * d_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] = beta * dr[(size_t)j * d_col_stride];
  }
}

static inline void mat2EwScaleInPlaceStrided(float *c, float beta, uint32_t N,
                                             uint32_t m0, uint32_t m1,
                                             uint32_t c_row_stride,
                                             uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] *= beta;
  }
}

static inline void mat2EwClearContiguous(float *c, uint32_t N, uint32_t m0,
                                         uint32_t m1, uint32_t c_row_stride,
                                         int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (use_nt) {
    mat2EwFillContiguous(c, 0.0f, N, m0, m1, c_row_stride, 1);
    return;
  }
  if (c_row_stride == N) {
    size_t count = (size_t)(m1 - m0) * (size_t)N;
    memset(c + (size_t)m0 * N, 0, count * sizeof(*c));
    return;
  }
  const size_t row_bytes = (size_t)N * sizeof(*c);
  for (uint32_t i = m0; i < m1; ++i)
    memset(c + (size_t)i * c_row_stride, 0, row_bytes);
}

static inline void mat2EwClearStrided(float *c, uint32_t N, uint32_t m0,
                                      uint32_t m1, uint32_t c_row_stride,
                                      uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] = 0.0f;
  }
}

static inline void mat2EwFillStrided(float *c, float value, uint32_t N,
                                     uint32_t m0, uint32_t m1,
                                     uint32_t c_row_stride,
                                     uint32_t c_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *cr = c + (size_t)i * c_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      cr[(size_t)j * c_col_stride] = value;
  }
}

// Overflow-checked uint64 addition helper for view element-span calculations.
static inline int mat2_add_u64_checked(uint64_t a, uint64_t b, uint64_t *out) {
  if (a > UINT64_MAX - b)
    return 0;
  *out = a + b;
  return 1;
}

// Compute the half-open byte interval [lo, hi) spanned by elements at offsets
// [0, max_elem_off] from `base` (inclusive of element `max_elem_off`). Uses
// `uintptr_t` so callers can test disjointness without UB on unrelated
// pointers. Returns 1 on success, 0 on overflow (callers should conservatively
// treat the views as potentially overlapping).
static inline int mat2_byte_span(const float *base, uint64_t max_elem_off,
                                 uintptr_t *lo, uintptr_t *hi) {
  if (max_elem_off == UINT64_MAX)
    return 0;
  uint64_t elem_span = max_elem_off + 1u;
  if (elem_span > (uint64_t)UINTPTR_MAX / sizeof(float))
    return 0;
  uintptr_t byte_span = (uintptr_t)elem_span * sizeof(float);
  uintptr_t start = (uintptr_t)base;
  if (start > UINTPTR_MAX - byte_span)
    return 0;
  *lo = start;
  *hi = start + byte_span;
  return 1;
}

// Shared 2-D disjoint copy row-range helpers (reused across Mat2 and Mat3).
static inline void
mat2EwCopyStrided(float *dst, const float *src, uint32_t N, uint32_t m0,
                  uint32_t m1, uint32_t dst_row_stride, uint32_t dst_col_stride,
                  uint32_t src_row_stride, uint32_t src_col_stride) {
  for (uint32_t i = m0; i < m1; ++i) {
    float *dr = dst + (size_t)i * dst_row_stride;
    const float *sr = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0; j < N; ++j)
      dr[(size_t)j * dst_col_stride] = sr[(size_t)j * src_col_stride];
  }
}

static inline void mat2EwCopyContiguous(float *dst, const float *src,
                                        uint32_t N, uint32_t m0, uint32_t m1,
                                        uint32_t dst_row_stride,
                                        uint32_t src_row_stride, int use_nt) {
  if (m0 >= m1 || N == 0)
    return;
  if (use_nt) {
    mat2EwCopyNtContiguous(dst, src, N, m0, m1, dst_row_stride, src_row_stride);
    return;
  }
  if (dst_row_stride == N && src_row_stride == N) {
    size_t count = (size_t)(m1 - m0) * (size_t)N;
    memcpy(dst + (size_t)m0 * N, src + (size_t)m0 * N, count * sizeof(*dst));
    return;
  }
  const size_t row_bytes = (size_t)N * sizeof(*dst);
  for (uint32_t i = m0; i < m1; ++i) {
    memcpy(dst + (size_t)i * dst_row_stride, src + (size_t)i * src_row_stride,
           row_bytes);
  }
}

static inline void mat2EwCopyColMajor(float *dst, const float *src, uint32_t N,
                                      uint32_t m0, uint32_t m1,
                                      uint32_t dst_col_stride,
                                      uint32_t src_col_stride) {
  if (m0 >= m1 || N == 0)
    return;
  const uint32_t rows = m1 - m0;
  if (m0 == 0 && rows == dst_col_stride && dst_col_stride == src_col_stride) {
    memcpy(dst, src, (size_t)rows * (size_t)N * sizeof(*dst));
    return;
  }
  const size_t col_bytes = (size_t)rows * sizeof(*dst);
  for (uint32_t j = 0; j < N; ++j) {
    memcpy(dst + (size_t)j * dst_col_stride + m0,
           src + (size_t)j * src_col_stride + m0, col_bytes);
  }
}

// Generic strided 1-D and row-streaming 2-D reduction helpers.
static inline double mat2EwSum1DStrided(const float *x, size_t count,
                                        uint32_t stride) {
  double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
  const size_t st = (size_t)stride;
  size_t j = 0u;
  for (; j + 4u <= count; j += 4u) {
    s0 += (double)x[(j + 0u) * st];
    s1 += (double)x[(j + 1u) * st];
    s2 += (double)x[(j + 2u) * st];
    s3 += (double)x[(j + 3u) * st];
  }
  double total = (s0 + s1) + (s2 + s3);
  for (; j < count; ++j)
    total += (double)x[j * st];
  return total;
}

static inline float mat2EwMax1DStrided(const float *x, size_t count,
                                       uint32_t stride) {
  const size_t st = (size_t)stride;
  float best = x[0];
  if (best != best)
    return best;
  for (size_t j = 1u; j < count; ++j) {
    float v = x[j * st];
    if (v != v)
      return v;
    if (v > best)
      best = v;
  }
  return best;
}

static inline uint32_t mat2EwArgmax1DStrided(const float *x, uint32_t count,
                                             uint32_t stride) {
  const size_t st = (size_t)stride;
  float best = x[0];
  if (best != best)
    return 0u;
  uint32_t best_idx = 0u;
  for (uint32_t j = 1u; j < count; ++j) {
    float v = x[(size_t)j * st];
    if (v != v)
      return j;
    if (v > best) {
      best = v;
      best_idx = j;
    }
  }
  return best_idx;
}

static inline void mat2EwColSumStrided(double *restrict acc,
                                       const float *restrict src,
                                       uint32_t width, uint32_t m0, uint32_t m1,
                                       uint32_t src_row_stride,
                                       uint32_t src_col_stride) {
  const size_t cs = (size_t)src_col_stride;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0u; j < width; ++j)
      acc[j] += (double)row[(size_t)j * cs];
  }
}

static inline void mat2EwColMaxStrided(float *restrict best,
                                       const float *restrict src,
                                       uint32_t width, uint32_t m0, uint32_t m1,
                                       uint32_t src_row_stride,
                                       uint32_t src_col_stride) {
  const size_t cs = (size_t)src_col_stride;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0u; j < width; ++j) {
      float b = best[j];
      float v = row[(size_t)j * cs];
      if (b == b && (v > b || v != v))
        best[j] = v;
    }
  }
}

static inline void mat2EwColArgmaxStrided(float *restrict best,
                                          uint32_t *restrict idx,
                                          const float *restrict src,
                                          uint32_t width, uint32_t m0,
                                          uint32_t m1, uint32_t src_row_stride,
                                          uint32_t src_col_stride) {
  const size_t cs = (size_t)src_col_stride;
  for (uint32_t i = m0; i < m1; ++i) {
    const float *row = src + (size_t)i * src_row_stride;
    for (uint32_t j = 0u; j < width; ++j) {
      float b = best[j];
      float v = row[(size_t)j * cs];
      if (b == b && (v > b || v != v)) {
        best[j] = v;
        idx[j] = i;
      }
    }
  }
}

// Cache-friendly sequential column-range axis-0 reduction helpers shared
// across Mat2 and Mat3 (zero heap allocation).
static inline void mat2EwReduceColsSumRange(float *dst, uint32_t dst_col_stride,
                                            const float *src, uint32_t rows,
                                            uint32_t c0, uint32_t c1,
                                            uint32_t src_row_stride,
                                            uint32_t src_col_stride,
                                            int is_mean) {
  if (c0 >= c1)
    return;
  if (rows == 0u) {
    for (uint32_t j = c0; j < c1; ++j)
      dst[(size_t)j * dst_col_stride] = 0.0f;
    return;
  }
  const double denom = (double)rows;
  if (src_row_stride == 1u) {
    for (uint32_t j = c0; j < c1; ++j) {
      double s = mat2EwSum1D(src + (size_t)j * src_col_stride, (size_t)rows);
      dst[(size_t)j * dst_col_stride] = is_mean ? (float)(s / denom) : (float)s;
    }
    return;
  }
  double acc[MAT2_REDUCE_COL_TILE];
  for (uint32_t j0 = c0; j0 < c1;) {
    const uint32_t w =
        (c1 - j0) < MAT2_REDUCE_COL_TILE ? (c1 - j0) : MAT2_REDUCE_COL_TILE;
    for (uint32_t k = 0u; k < w; ++k)
      acc[k] = 0.0;
    if (src_col_stride == 1u) {
      mat2EwColSumContiguous(acc, src + j0, w, 0u, rows, src_row_stride);
    } else {
      mat2EwColSumStrided(acc, src + (size_t)j0 * src_col_stride, w, 0u, rows,
                          src_row_stride, src_col_stride);
    }
    if (is_mean) {
      for (uint32_t k = 0u; k < w; ++k)
        dst[(size_t)(j0 + k) * dst_col_stride] = (float)(acc[k] / denom);
    } else {
      for (uint32_t k = 0u; k < w; ++k)
        dst[(size_t)(j0 + k) * dst_col_stride] = (float)acc[k];
    }
    j0 += w;
  }
}

static inline void mat2EwReduceColsMaxRange(float *dst, uint32_t dst_col_stride,
                                            const float *src, uint32_t rows,
                                            uint32_t c0, uint32_t c1,
                                            uint32_t src_row_stride,
                                            uint32_t src_col_stride) {
  if (c0 >= c1)
    return;
  if (src_row_stride == 1u) {
    for (uint32_t j = c0; j < c1; ++j) {
      dst[(size_t)j * dst_col_stride] =
          mat2EwMax1D(src + (size_t)j * src_col_stride, (size_t)rows);
    }
    return;
  }
  float best[MAT2_REDUCE_COL_TILE];
  for (uint32_t j0 = c0; j0 < c1;) {
    const uint32_t w =
        (c1 - j0) < MAT2_REDUCE_COL_TILE ? (c1 - j0) : MAT2_REDUCE_COL_TILE;
    if (src_col_stride == 1u) {
      memcpy(best, src + j0, (size_t)w * sizeof(float));
      if (rows > 1u)
        mat2EwColMaxContiguous(best, src + j0, w, 1u, rows, src_row_stride);
    } else {
      for (uint32_t k = 0u; k < w; ++k)
        best[k] = src[(size_t)(j0 + k) * src_col_stride];
      if (rows > 1u) {
        mat2EwColMaxStrided(best, src + (size_t)j0 * src_col_stride, w, 1u,
                            rows, src_row_stride, src_col_stride);
      }
    }
    if (dst_col_stride == 1u) {
      memcpy(dst + j0, best, (size_t)w * sizeof(float));
    } else {
      for (uint32_t k = 0u; k < w; ++k)
        dst[(size_t)(j0 + k) * dst_col_stride] = best[k];
    }
    j0 += w;
  }
}

static inline void mat2EwReduceColsArgmaxRange(uint32_t *dst_indices,
                                               const float *src, uint32_t rows,
                                               uint32_t c0, uint32_t c1,
                                               uint32_t src_row_stride,
                                               uint32_t src_col_stride) {
  if (c0 >= c1)
    return;
  if (src_row_stride == 1u) {
    for (uint32_t j = c0; j < c1; ++j) {
      dst_indices[j] = mat2EwArgmax1D(src + (size_t)j * src_col_stride, rows);
    }
    return;
  }
  float best[MAT2_REDUCE_COL_TILE];
  uint32_t idx[MAT2_REDUCE_COL_TILE];
  for (uint32_t j0 = c0; j0 < c1;) {
    const uint32_t w =
        (c1 - j0) < MAT2_REDUCE_COL_TILE ? (c1 - j0) : MAT2_REDUCE_COL_TILE;
    memset(idx, 0, (size_t)w * sizeof(uint32_t));
    if (src_col_stride == 1u) {
      memcpy(best, src + j0, (size_t)w * sizeof(float));
      if (rows > 1u) {
        mat2EwColArgmaxContiguous(best, idx, src + j0, w, 1u, rows,
                                  src_row_stride);
      }
    } else {
      for (uint32_t k = 0u; k < w; ++k)
        best[k] = src[(size_t)(j0 + k) * src_col_stride];
      if (rows > 1u) {
        mat2EwColArgmaxStrided(best, idx, src + (size_t)j0 * src_col_stride, w,
                               1u, rows, src_row_stride, src_col_stride);
      }
    }
    memcpy(dst_indices + j0, idx, (size_t)w * sizeof(uint32_t));
    j0 += w;
  }
}

// =============================== Block Mapping ==============================

// Shared chunked and staged block-mapping helpers for Mat2 and Mat3.
static inline void
mat2EwCallBlockChunked(void (*fn)(float *, const float *, uint32_t, void *),
                       float *dst, const float *src, size_t len, void *ctx) {
  size_t off = 0u;
  while (off < len) {
    size_t rem = len - off;
    uint32_t chunk = rem > (size_t)MAT2_MAP_BLOCK_MAX_CALL
                         ? MAT2_MAP_BLOCK_MAX_CALL
                         : (uint32_t)rem;
    fn(dst + off, src + off, chunk, ctx);
    off += (size_t)chunk;
  }
}

static inline void
mat2EwCallBlockScalar1D(void (*fn)(float *, const float *, uint32_t, void *),
                        float *dst, float val, size_t len, void *ctx) {
  if (len == 0u)
    return;
  MAT2_ALIGN(64) float tmp_src[MAT2_MAP_BLOCK_STAGE_LEN];
  const uint32_t fill_n = len < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                              ? (uint32_t)len
                              : MAT2_MAP_BLOCK_STAGE_LEN;
  for (uint32_t t = 0u; t < fill_n; ++t)
    tmp_src[t] = val;
  size_t off = 0u;
  while (off < len) {
    size_t rem = len - off;
    uint32_t w = rem < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                     ? (uint32_t)rem
                     : MAT2_MAP_BLOCK_STAGE_LEN;
    fn(dst + off, tmp_src, w, ctx);
    off += (size_t)w;
  }
}

static inline void
mat2EwMapBlockRows(float *dst, const float *src,
                   void (*fn)(float *, const float *, uint32_t, void *),
                   void *ctx, uint32_t N, uint32_t m0, uint32_t m1,
                   uint32_t dst_rs, uint32_t dst_cs, uint32_t src_rs,
                   uint32_t src_cs) {
  if (m0 >= m1 || N == 0u)
    return;
  if (dst_cs == 1u && src_cs == 1u) {
    if (dst_rs == N && src_rs == N) {
      const size_t off = (size_t)m0 * (size_t)N;
      const size_t count = (size_t)(m1 - m0) * (size_t)N;
      mat2EwCallBlockChunked(fn, dst + off, src + off, count, ctx);
      return;
    }
    for (uint32_t i = m0; i < m1; ++i) {
      mat2EwCallBlockChunked(fn, dst + (size_t)i * dst_rs,
                             src + (size_t)i * src_rs, (size_t)N, ctx);
    }
    return;
  }
  if (dst_cs == 1u && src_cs == 0u && src_rs == 0u && dst_rs == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    mat2EwCallBlockScalar1D(fn, dst + off, src[0], count, ctx);
    return;
  }

  MAT2_ALIGN(64) float tmp_dst[MAT2_MAP_BLOCK_STAGE_LEN];
  MAT2_ALIGN(64) float tmp_src[MAT2_MAP_BLOCK_STAGE_LEN];
  const uint32_t tile_n =
      N < MAT2_MAP_BLOCK_STAGE_LEN ? N : MAT2_MAP_BLOCK_STAGE_LEN;
  if (src_cs == 0u && src_rs == 0u) {
    const float sv = src[0];
    for (uint32_t t = 0u; t < tile_n; ++t)
      tmp_src[t] = sv;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *dr = dst + (size_t)i * dst_rs;
    const float *sr = src + (size_t)i * src_rs;
    if (src_cs == 0u && src_rs != 0u) {
      const float sv = sr[0];
      for (uint32_t t = 0u; t < tile_n; ++t)
        tmp_src[t] = sv;
    }
    for (uint32_t j = 0u; j < N;) {
      const uint32_t w = (N - j) < MAT2_MAP_BLOCK_STAGE_LEN
                             ? (N - j)
                             : MAT2_MAP_BLOCK_STAGE_LEN;
      const float *sp;
      if (src_cs == 1u) {
        sp = sr + j;
      } else if (src_cs == 0u) {
        sp = tmp_src;
      } else {
        for (uint32_t t = 0u; t < w; ++t)
          tmp_src[t] = sr[(size_t)(j + t) * src_cs];
        sp = tmp_src;
      }
      float *dp = (dst_cs == 1u) ? (dr + j) : tmp_dst;
      fn(dp, sp, w, ctx);
      if (dst_cs != 1u) {
        for (uint32_t t = 0u; t < w; ++t)
          dr[(size_t)(j + t) * dst_cs] = tmp_dst[t];
      }
      j += w;
    }
  }
}

static inline void mat2EwCallBlock2Chunked(
    void (*fn)(float *, const float *, const float *, uint32_t, void *),
    float *dst, const float *a, const float *b, size_t len, void *ctx) {
  size_t off = 0u;
  while (off < len) {
    size_t rem = len - off;
    uint32_t chunk = rem > (size_t)MAT2_MAP_BLOCK_MAX_CALL
                         ? MAT2_MAP_BLOCK_MAX_CALL
                         : (uint32_t)rem;
    fn(dst + off, a + off, b + off, chunk, ctx);
    off += (size_t)chunk;
  }
}

static inline void mat2EwCallBlock2Scalar1D(
    void (*fn)(float *, const float *, const float *, uint32_t, void *),
    float *dst, const float *vec, float sval, int scalar_is_a, size_t len,
    void *ctx) {
  if (len == 0u)
    return;
  MAT2_ALIGN(64) float tmp_s[MAT2_MAP_BLOCK_STAGE_LEN];
  const uint32_t fill_n = len < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                              ? (uint32_t)len
                              : MAT2_MAP_BLOCK_STAGE_LEN;
  for (uint32_t t = 0u; t < fill_n; ++t)
    tmp_s[t] = sval;
  size_t off = 0u;
  if (!scalar_is_a) {
    while (off < len) {
      size_t rem = len - off;
      uint32_t w = rem < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                       ? (uint32_t)rem
                       : MAT2_MAP_BLOCK_STAGE_LEN;
      fn(dst + off, vec + off, tmp_s, w, ctx);
      off += (size_t)w;
    }
  } else {
    while (off < len) {
      size_t rem = len - off;
      uint32_t w = rem < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                       ? (uint32_t)rem
                       : MAT2_MAP_BLOCK_STAGE_LEN;
      fn(dst + off, tmp_s, vec + off, w, ctx);
      off += (size_t)w;
    }
  }
}

static inline void mat2EwCallBlock2ScalarScalar1D(
    void (*fn)(float *, const float *, const float *, uint32_t, void *),
    float *dst, float aval, float bval, size_t len, void *ctx) {
  if (len == 0u)
    return;
  MAT2_ALIGN(64) float tmp_a[MAT2_MAP_BLOCK_STAGE_LEN];
  MAT2_ALIGN(64) float tmp_b[MAT2_MAP_BLOCK_STAGE_LEN];
  const uint32_t fill_n = len < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                              ? (uint32_t)len
                              : MAT2_MAP_BLOCK_STAGE_LEN;
  for (uint32_t t = 0u; t < fill_n; ++t) {
    tmp_a[t] = aval;
    tmp_b[t] = bval;
  }
  size_t off = 0u;
  while (off < len) {
    size_t rem = len - off;
    uint32_t w = rem < (size_t)MAT2_MAP_BLOCK_STAGE_LEN
                     ? (uint32_t)rem
                     : MAT2_MAP_BLOCK_STAGE_LEN;
    fn(dst + off, tmp_a, tmp_b, w, ctx);
    off += (size_t)w;
  }
}

static inline void mat2EwMapBlock2Rows(
    float *dst, const float *a, const float *b,
    void (*fn)(float *, const float *, const float *, uint32_t, void *),
    void *ctx, uint32_t N, uint32_t m0, uint32_t m1, uint32_t dst_rs,
    uint32_t dst_cs, uint32_t a_rs, uint32_t a_cs, uint32_t b_rs,
    uint32_t b_cs) {
  if (m0 >= m1 || N == 0u)
    return;
  if (dst_cs == 1u && a_cs == 1u && b_cs == 1u) {
    if (dst_rs == N && a_rs == N && b_rs == N) {
      const size_t off = (size_t)m0 * (size_t)N;
      const size_t count = (size_t)(m1 - m0) * (size_t)N;
      mat2EwCallBlock2Chunked(fn, dst + off, a + off, b + off, count, ctx);
      return;
    }
    for (uint32_t i = m0; i < m1; ++i) {
      mat2EwCallBlock2Chunked(fn, dst + (size_t)i * dst_rs,
                              a + (size_t)i * a_rs, b + (size_t)i * b_rs,
                              (size_t)N, ctx);
    }
    return;
  }
  if (dst_cs == 1u && dst_rs == N) {
    const size_t off = (size_t)m0 * (size_t)N;
    const size_t count = (size_t)(m1 - m0) * (size_t)N;
    if (a_cs == 1u && a_rs == N && b_cs == 0u && b_rs == 0u) {
      mat2EwCallBlock2Scalar1D(fn, dst + off, a + off, b[0], 0, count, ctx);
      return;
    }
    if (a_cs == 0u && a_rs == 0u && b_cs == 1u && b_rs == N) {
      mat2EwCallBlock2Scalar1D(fn, dst + off, b + off, a[0], 1, count, ctx);
      return;
    }
    if (a_cs == 0u && a_rs == 0u && b_cs == 0u && b_rs == 0u) {
      mat2EwCallBlock2ScalarScalar1D(fn, dst + off, a[0], b[0], count, ctx);
      return;
    }
  }

  MAT2_ALIGN(64) float tmp_dst[MAT2_MAP_BLOCK_STAGE_LEN];
  MAT2_ALIGN(64) float tmp_a[MAT2_MAP_BLOCK_STAGE_LEN];
  MAT2_ALIGN(64) float tmp_b[MAT2_MAP_BLOCK_STAGE_LEN];
  const uint32_t tile_n =
      N < MAT2_MAP_BLOCK_STAGE_LEN ? N : MAT2_MAP_BLOCK_STAGE_LEN;
  if (a_cs == 0u && a_rs == 0u) {
    const float av = a[0];
    for (uint32_t t = 0u; t < tile_n; ++t)
      tmp_a[t] = av;
  }
  if (b_cs == 0u && b_rs == 0u) {
    const float bv = b[0];
    for (uint32_t t = 0u; t < tile_n; ++t)
      tmp_b[t] = bv;
  }
  for (uint32_t i = m0; i < m1; ++i) {
    float *dr = dst + (size_t)i * dst_rs;
    const float *ar = a + (size_t)i * a_rs;
    const float *br = b + (size_t)i * b_rs;
    if (a_cs == 0u && a_rs != 0u) {
      const float av = ar[0];
      for (uint32_t t = 0u; t < tile_n; ++t)
        tmp_a[t] = av;
    }
    if (b_cs == 0u && b_rs != 0u) {
      const float bv = br[0];
      for (uint32_t t = 0u; t < tile_n; ++t)
        tmp_b[t] = bv;
    }
    for (uint32_t j = 0u; j < N;) {
      const uint32_t w = (N - j) < MAT2_MAP_BLOCK_STAGE_LEN
                             ? (N - j)
                             : MAT2_MAP_BLOCK_STAGE_LEN;
      const float *ap;
      if (a_cs == 1u) {
        ap = ar + j;
      } else if (a_cs == 0u) {
        ap = tmp_a;
      } else {
        for (uint32_t t = 0u; t < w; ++t)
          tmp_a[t] = ar[(size_t)(j + t) * a_cs];
        ap = tmp_a;
      }
      const float *bp;
      if (b_cs == 1u) {
        bp = br + j;
      } else if (b_cs == 0u) {
        bp = tmp_b;
      } else {
        for (uint32_t t = 0u; t < w; ++t)
          tmp_b[t] = br[(size_t)(j + t) * b_cs];
        bp = tmp_b;
      }
      float *dp = (dst_cs == 1u) ? (dr + j) : tmp_dst;
      fn(dp, ap, bp, w, ctx);
      if (dst_cs != 1u) {
        for (uint32_t t = 0u; t < w; ++t)
          dr[(size_t)(j + t) * dst_cs] = tmp_dst[t];
      }
      j += w;
    }
  }
}

#endif // MAT2_KERNELS_EW_KERNEL_H
