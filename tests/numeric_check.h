#ifndef MAT_TEST_NUMERIC_CHECK_H
#define MAT_TEST_NUMERIC_CHECK_H

#include <math.h>

// For cases with finite inputs and a finite reference. Tests expecting NaN or
// infinity use their own IEEE comparisons.
static inline int finite_close(double got, double expected, double tolerance) {
  return isfinite(tolerance) && fabs(got - expected) <= tolerance;
}

#endif // MAT_TEST_NUMERIC_CHECK_H
