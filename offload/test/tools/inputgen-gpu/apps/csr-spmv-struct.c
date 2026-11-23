// A sparse matrix-vector product in compressed sparse row form, as in HPCG's
// SpMV: the matrix is one struct of a row count and three arrays, which every
// thread shares, and each of two teams of 8 threads' threads multiplies its
// own row into a shared output vector. A row past the row count gives 0, and
// a row whose bounds do not ascend has no entries. Each thread returns its
// row's product, truncated, and some are nonzero; the output vector, which
// only the threads' writes reach, has a digest, the same in the three modes of
// one record. Written from scratch for this test.
// HPCG: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build spmv -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=8 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build spmv -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=8 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: cmp %t.O0.gen %t.O0.rep
// RUN: cmp %t.O0.gen %t.O0.chk
// RUN: cmp %t.O2.gen %t.O2.rep
// RUN: cmp %t.O2.gen %t.O2.chk
// RUN: FileCheck %s < %t.O0.gen
// RUN: grep -q '^result\[[0-9]*\] = [1-9-]' %t.O0.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+24 = 0x{{[0-9a-f]+}}{{$}}

#include "gpu-thread-id.h"

struct Csr {
  int Rows;
  const int *RowBounds;
  const int *Columns;
  const double *Values;
};

long spmv(const struct Csr *A, const double *X, double *Y) {
  long Row = GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID();
  if (Row >= A->Rows)
    return 0;
  double Sum = 0;
  for (int J = A->RowBounds[Row]; J < A->RowBounds[Row + 1]; ++J)
    Sum += A->Values[J] * X[A->Columns[J]];
  Y[Row] = Sum;
  return (long)Sum;
}
