#include "elementwise.h"
#include "mul.h"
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

  return 0;
}
