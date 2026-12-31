#include "elementwise.h"
#include "mul.h"
#include "reduce.h"
#include "utils.h"
#include <cassert>
#include <cstdint>

extern "C" {
float cpp_init_fn(uint32_t row, uint32_t col, void *ctx) {
  (void)ctx;
  return static_cast<float>(row * 2u + col + 1u);
}

float cpp_scale_fn(float x, void *ctx) {
  const float *k = static_cast<const float *>(ctx);
  return x * (*k);
}

void cpp_block_scale_fn(float *dst, const float *src, uint32_t n, void *ctx) {
  const float *k = static_cast<const float *>(ctx);
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = src[i] * (*k);
}

void cpp_block2_axpy_fn(float *dst, const float *a, const float *b, uint32_t n,
                        void *ctx) {
  const float *k = static_cast<const float *>(ctx);
  for (uint32_t i = 0; i < n; ++i)
    dst[i] = a[i] + (*k) * b[i];
}
}

int main() {
  float a[4] = {};
  float b[4] = {5.0f, 6.0f, 7.0f, 8.0f};
  float c[4] = {};
  float d[4] = {};

  Mat2 A{2, 2, 2, 1, a};
  Mat2 B{2, 2, 2, 1, b};
  Mat2 C{2, 2, 2, 1, c};
  Mat2 D{2, 2, 2, 1, d};

  initMat2(&A, cpp_init_fn, nullptr);
  assert(a[0] == 1.0f && a[1] == 2.0f && a[2] == 3.0f && a[3] == 4.0f);

  mulMat2(&C, &A, &B);
  assert(c[0] == 19.0f && c[1] == 22.0f && c[2] == 43.0f && c[3] == 50.0f);

  fillMat2(&D, 2.0f);
  assert(d[0] == 2.0f && d[1] == 2.0f && d[2] == 2.0f && d[3] == 2.0f);

  gemmMat2(&C, &A, &B, 2.0f, &D, 3.0f);
  assert(c[0] == 44.0f && c[1] == 50.0f && c[2] == 92.0f && c[3] == 106.0f);

  addMat2InPlace(&C, &A);
  assert(c[0] == 45.0f && c[1] == 52.0f && c[2] == 95.0f && c[3] == 110.0f);

  subtractMat2(&C, &B, &A);
  assert(c[0] == 4.0f && c[1] == 4.0f && c[2] == 4.0f && c[3] == 4.0f);

  subtractMat2InPlace(&C, &A);
  assert(c[0] == 3.0f && c[1] == 2.0f && c[2] == 1.0f && c[3] == 0.0f);

  mulElemMat2(&C, &A, &B);
  assert(c[0] == 5.0f && c[1] == 12.0f && c[2] == 21.0f && c[3] == 32.0f);

  mulElemMat2InPlace(&C, &A);
  assert(c[0] == 5.0f && c[1] == 24.0f && c[2] == 63.0f && c[3] == 128.0f);

  // Restore C = 2*A*B + 3*D + A for subMat2 / copySubMat2 checks below.
  gemmMat2(&C, &A, &B, 2.0f, &D, 3.0f);
  addMat2InPlace(&C, &A);

  copyMat2(&D, &A);
  assert(d[0] == 1.0f && d[1] == 2.0f && d[2] == 3.0f && d[3] == 4.0f);

  Mat2 S = subMat2(&C, 0, 1, 2, 1);
  assert(S.rows == 2 && S.cols == 1 && S.data[0] == 52.0f &&
         S.data[S.row_stride] == 110.0f);

  copySubMat2(&D, 0, 0, &C, 0, 1, 2, 1);
  assert(d[0] == 52.0f && d[1] == 2.0f && d[2] == 110.0f && d[3] == 4.0f);

  float k2 = 2.0f;
  float k3 = 3.0f;
  mapMat2(&D, &A, cpp_scale_fn, &k2);
  assert(d[0] == 2.0f && d[1] == 4.0f && d[2] == 6.0f && d[3] == 8.0f);

  mapMat2Parallel(&D, &A, cpp_scale_fn, &k3);
  assert(d[0] == 3.0f && d[1] == 6.0f && d[2] == 9.0f && d[3] == 12.0f);

  float r2_buf[4] = {5.0f, 2.0f, 3.0f, 4.0f};
  Mat2 R2{2, 2, 2, 1, r2_buf};
  assert(sumMat2(&R2) == 14.0f);
  assert(meanMat2(&R2) == 3.5f);
  assert(maxMat2(&R2) == 5.0f);

  float r2_ax0[2] = {};
  float r2_ax1[2] = {};
  uint32_t idx2[2] = {};
  Mat2 D2_ax0{1, 2, 2, 1, r2_ax0};
  Mat2 D2_ax1{2, 1, 1, 1, r2_ax1};

  reduceSumMat2(&D2_ax0, &R2, 0);
  assert(r2_ax0[0] == 8.0f && r2_ax0[1] == 6.0f);
  reduceMeanMat2(&D2_ax0, &R2, 0);
  assert(r2_ax0[0] == 4.0f && r2_ax0[1] == 3.0f);
  reduceMaxMat2(&D2_ax0, &R2, 0);
  assert(r2_ax0[0] == 5.0f && r2_ax0[1] == 4.0f);
  argmaxMat2(idx2, &R2, 0);
  assert(idx2[0] == 0u && idx2[1] == 1u);

  reduceSumMat2(&D2_ax1, &R2, 1);
  assert(r2_ax1[0] == 7.0f && r2_ax1[1] == 7.0f);
  reduceMeanMat2(&D2_ax1, &R2, 1);
  assert(r2_ax1[0] == 3.5f && r2_ax1[1] == 3.5f);
  reduceMaxMat2(&D2_ax1, &R2, 1);
  assert(r2_ax1[0] == 5.0f && r2_ax1[1] == 4.0f);
  argmaxMat2(idx2, &R2, 1);
  assert(idx2[0] == 0u && idx2[1] == 1u);

  float a3[8] = {1.0f, 2.0f, 3.0f, 4.0f, 2.0f, 0.0f, 0.0f, 2.0f};
  float b3[8] = {5.0f, 6.0f, 7.0f, 8.0f, 1.0f, 3.0f, 5.0f, 7.0f};
  float c3[8] = {};
  float m3[8] = {};

  Mat3 A3{2, 2, 2, 4, 2, 1, a3};
  Mat3 B3{2, 2, 2, 4, 2, 1, b3};
  Mat3 C3{2, 2, 2, 4, 2, 1, c3};
  Mat3 M3{2, 2, 2, 4, 2, 1, m3};

  mulMat3(&C3, &A3, &B3);
  assert(c3[0] == 19.0f && c3[1] == 22.0f && c3[2] == 43.0f && c3[3] == 50.0f);
  assert(c3[4] == 2.0f && c3[5] == 6.0f && c3[6] == 10.0f && c3[7] == 14.0f);

  mapMat3Parallel(&M3, &C3, cpp_scale_fn, &k2);
  assert(m3[0] == 38.0f && m3[1] == 44.0f && m3[2] == 86.0f && m3[3] == 100.0f);
  assert(m3[4] == 4.0f && m3[5] == 12.0f && m3[6] == 20.0f && m3[7] == 28.0f);

  subtractMat3(&C3, &B3, &A3);
  assert(c3[0] == 4.0f && c3[1] == 4.0f && c3[2] == 4.0f && c3[3] == 4.0f);
  assert(c3[4] == -1.0f && c3[5] == 3.0f && c3[6] == 5.0f && c3[7] == 5.0f);

  subtractMat3InPlace(&C3, &A3);
  assert(c3[0] == 3.0f && c3[1] == 2.0f && c3[2] == 1.0f && c3[3] == 0.0f);
  assert(c3[4] == -3.0f && c3[5] == 3.0f && c3[6] == 5.0f && c3[7] == 3.0f);

  mulElemMat3(&C3, &A3, &B3);
  assert(c3[0] == 5.0f && c3[1] == 12.0f && c3[2] == 21.0f && c3[3] == 32.0f);
  assert(c3[4] == 2.0f && c3[5] == 0.0f && c3[6] == 0.0f && c3[7] == 14.0f);

  mulElemMat3InPlace(&C3, &A3);
  assert(c3[0] == 5.0f && c3[1] == 24.0f && c3[2] == 63.0f && c3[3] == 128.0f);
  assert(c3[4] == 4.0f && c3[5] == 0.0f && c3[6] == 0.0f && c3[7] == 28.0f);

  float r3_buf[8] = {1.0f, 6.0f, 4.0f, 2.0f, 5.0f, 3.0f, 0.0f, 7.0f};
  Mat3 R3{2, 2, 2, 4, 2, 1, r3_buf};
  assert(sumMat3(&R3) == 28.0f);
  assert(meanMat3(&R3) == 3.5f);
  assert(maxMat3(&R3) == 7.0f);

  float r3_out[4] = {};
  uint32_t idx3[4] = {};

  Mat3 D3_ax0{1, 2, 2, 4, 2, 1, r3_out};
  reduceSumMat3(&D3_ax0, &R3, 0);
  assert(r3_out[0] == 6.0f && r3_out[1] == 9.0f && r3_out[2] == 4.0f &&
         r3_out[3] == 9.0f);
  reduceMeanMat3(&D3_ax0, &R3, 0);
  assert(r3_out[0] == 3.0f && r3_out[1] == 4.5f && r3_out[2] == 2.0f &&
         r3_out[3] == 4.5f);
  reduceMaxMat3(&D3_ax0, &R3, 0);
  assert(r3_out[0] == 5.0f && r3_out[1] == 6.0f && r3_out[2] == 4.0f &&
         r3_out[3] == 7.0f);
  argmaxMat3(idx3, &R3, 0);
  assert(idx3[0] == 1u && idx3[1] == 0u && idx3[2] == 0u && idx3[3] == 1u);

  Mat3 D3_ax1{2, 1, 2, 2, 2, 1, r3_out};
  reduceSumMat3(&D3_ax1, &R3, 1);
  assert(r3_out[0] == 5.0f && r3_out[1] == 8.0f && r3_out[2] == 5.0f &&
         r3_out[3] == 10.0f);
  reduceMeanMat3(&D3_ax1, &R3, 1);
  assert(r3_out[0] == 2.5f && r3_out[1] == 4.0f && r3_out[2] == 2.5f &&
         r3_out[3] == 5.0f);
  reduceMaxMat3(&D3_ax1, &R3, 1);
  assert(r3_out[0] == 4.0f && r3_out[1] == 6.0f && r3_out[2] == 5.0f &&
         r3_out[3] == 7.0f);
  argmaxMat3(idx3, &R3, 1);
  assert(idx3[0] == 1u && idx3[1] == 0u && idx3[2] == 0u && idx3[3] == 1u);

  Mat3 D3_ax2{2, 2, 1, 2, 1, 1, r3_out};
  reduceSumMat3(&D3_ax2, &R3, 2);
  assert(r3_out[0] == 7.0f && r3_out[1] == 6.0f && r3_out[2] == 8.0f &&
         r3_out[3] == 7.0f);
  reduceMeanMat3(&D3_ax2, &R3, 2);
  assert(r3_out[0] == 3.5f && r3_out[1] == 3.0f && r3_out[2] == 4.0f &&
         r3_out[3] == 3.5f);
  reduceMaxMat3(&D3_ax2, &R3, 2);
  assert(r3_out[0] == 6.0f && r3_out[1] == 4.0f && r3_out[2] == 5.0f &&
         r3_out[3] == 7.0f);
  argmaxMat3(idx3, &R3, 2);
  assert(idx3[0] == 1u && idx3[1] == 0u && idx3[2] == 0u && idx3[3] == 1u);

  // P1: Mat2 broadcast elementwise, block map, and [1, N] GEMM bias.
  float row2_buf[2] = {10.0f, 20.0f};
  float col2_buf[2] = {2.0f, 3.0f};
  Mat2 Row2{1, 2, 2, 1, row2_buf};
  Mat2 Col2{2, 1, 1, 1, col2_buf};

  addMat2(&C, &A, &Row2);
  assert(c[0] == 11.0f && c[1] == 22.0f && c[2] == 13.0f && c[3] == 24.0f);
  addMat2InPlace(&C, &Col2);
  assert(c[0] == 13.0f && c[1] == 24.0f && c[2] == 16.0f && c[3] == 27.0f);
  subtractMat2(&C, &Row2, &Col2);
  assert(c[0] == 8.0f && c[1] == 18.0f && c[2] == 7.0f && c[3] == 17.0f);
  subtractMat2InPlace(&C, &Row2);
  assert(c[0] == -2.0f && c[1] == -2.0f && c[2] == -3.0f && c[3] == -3.0f);
  mulElemMat2(&C, &A, &Col2);
  assert(c[0] == 2.0f && c[1] == 4.0f && c[2] == 9.0f && c[3] == 12.0f);
  mulElemMat2InPlace(&C, &Row2);
  assert(c[0] == 20.0f && c[1] == 80.0f && c[2] == 90.0f && c[3] == 240.0f);
  axpyMat2(&C, 0.5f, &Row2);
  assert(c[0] == 25.0f && c[1] == 90.0f && c[2] == 95.0f && c[3] == 250.0f);

  mapBlockMat2(&D, &Row2, cpp_block_scale_fn, &k2);
  assert(d[0] == 20.0f && d[1] == 40.0f && d[2] == 20.0f && d[3] == 40.0f);
  mapBlockMat2Parallel(&D, &Col2, cpp_block_scale_fn, &k3);
  assert(d[0] == 6.0f && d[1] == 6.0f && d[2] == 9.0f && d[3] == 9.0f);
  mapBlock2Mat2(&D, &A, &Row2, cpp_block2_axpy_fn, &k2);
  assert(d[0] == 21.0f && d[1] == 42.0f && d[2] == 23.0f && d[3] == 44.0f);
  mapBlock2Mat2Parallel(&D, &Col2, &Row2, cpp_block2_axpy_fn, &k3);
  assert(d[0] == 32.0f && d[1] == 62.0f && d[2] == 33.0f && d[3] == 63.0f);

  gemmMat2(&C, &A, &B, 1.0f, &Row2, 2.0f);
  assert(c[0] == 39.0f && c[1] == 62.0f && c[2] == 63.0f && c[3] == 90.0f);

  // P1: Mat3 broadcast elementwise, block map, and [1, 1, N] GEMM bias.
  float row3_buf[2] = {10.0f, 20.0f};
  float col3_buf[2] = {2.0f, 3.0f};
  Mat3 Row3{1, 1, 2, 2, 2, 1, row3_buf};
  Mat3 Col3{1, 2, 1, 2, 1, 1, col3_buf};

  addMat3(&C3, &A3, &Row3);
  assert(c3[0] == 11.0f && c3[1] == 22.0f && c3[2] == 13.0f && c3[3] == 24.0f);
  assert(c3[4] == 12.0f && c3[5] == 20.0f && c3[6] == 10.0f && c3[7] == 22.0f);
  addMat3InPlace(&C3, &Col3);
  assert(c3[0] == 13.0f && c3[1] == 24.0f && c3[2] == 16.0f && c3[3] == 27.0f);
  assert(c3[4] == 14.0f && c3[5] == 22.0f && c3[6] == 13.0f && c3[7] == 25.0f);
  subtractMat3(&C3, &Row3, &Col3);
  assert(c3[0] == 8.0f && c3[1] == 18.0f && c3[2] == 7.0f && c3[3] == 17.0f);
  assert(c3[4] == 8.0f && c3[5] == 18.0f && c3[6] == 7.0f && c3[7] == 17.0f);
  subtractMat3InPlace(&C3, &Row3);
  assert(c3[0] == -2.0f && c3[1] == -2.0f && c3[2] == -3.0f && c3[3] == -3.0f);
  assert(c3[4] == -2.0f && c3[5] == -2.0f && c3[6] == -3.0f && c3[7] == -3.0f);
  mulElemMat3(&C3, &A3, &Col3);
  assert(c3[0] == 2.0f && c3[1] == 4.0f && c3[2] == 9.0f && c3[3] == 12.0f);
  assert(c3[4] == 4.0f && c3[5] == 0.0f && c3[6] == 0.0f && c3[7] == 6.0f);
  mulElemMat3InPlace(&C3, &Row3);
  assert(c3[0] == 20.0f && c3[1] == 80.0f && c3[2] == 90.0f && c3[3] == 240.0f);
  assert(c3[4] == 40.0f && c3[5] == 0.0f && c3[6] == 0.0f && c3[7] == 120.0f);
  axpyMat3(&C3, 0.5f, &Row3);
  assert(c3[0] == 25.0f && c3[1] == 90.0f && c3[2] == 95.0f && c3[3] == 250.0f);
  assert(c3[4] == 45.0f && c3[5] == 10.0f && c3[6] == 5.0f && c3[7] == 130.0f);

  mapBlockMat3(&M3, &Row3, cpp_block_scale_fn, &k2);
  assert(m3[0] == 20.0f && m3[1] == 40.0f && m3[2] == 20.0f && m3[3] == 40.0f);
  assert(m3[4] == 20.0f && m3[5] == 40.0f && m3[6] == 20.0f && m3[7] == 40.0f);
  mapBlockMat3Parallel(&M3, &Col3, cpp_block_scale_fn, &k3);
  assert(m3[0] == 6.0f && m3[1] == 6.0f && m3[2] == 9.0f && m3[3] == 9.0f);
  assert(m3[4] == 6.0f && m3[5] == 6.0f && m3[6] == 9.0f && m3[7] == 9.0f);
  mapBlock2Mat3(&M3, &A3, &Row3, cpp_block2_axpy_fn, &k2);
  assert(m3[0] == 21.0f && m3[1] == 42.0f && m3[2] == 23.0f && m3[3] == 44.0f);
  assert(m3[4] == 22.0f && m3[5] == 40.0f && m3[6] == 20.0f && m3[7] == 42.0f);
  mapBlock2Mat3Parallel(&M3, &Col3, &Row3, cpp_block2_axpy_fn, &k3);
  assert(m3[0] == 32.0f && m3[1] == 62.0f && m3[2] == 33.0f && m3[3] == 63.0f);
  assert(m3[4] == 32.0f && m3[5] == 62.0f && m3[6] == 33.0f && m3[7] == 63.0f);

  gemmMat3(&C3, &A3, &B3, 1.0f, &Row3, 2.0f);
  assert(c3[0] == 39.0f && c3[1] == 62.0f && c3[2] == 63.0f && c3[3] == 90.0f);
  assert(c3[4] == 22.0f && c3[5] == 46.0f && c3[6] == 30.0f && c3[7] == 54.0f);

  return 0;
}
