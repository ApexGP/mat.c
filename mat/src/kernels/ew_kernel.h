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
void mat2EwCopyTransposedAvx2(float *restrict dst, const float *restrict src,
                              uint32_t N, uint32_t m0, uint32_t m1,
                              uint32_t dst_row_stride, uint32_t dst_col_stride,
                              uint32_t src_row_stride, uint32_t src_col_stride,
                              int use_nt);
void mat2EwTransposeSquareInPlaceBlockRowAvx2(float *p, uint32_t N, uint32_t rs,
                                              uint32_t br);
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

#endif // MAT2_KERNELS_EW_KERNEL_H
