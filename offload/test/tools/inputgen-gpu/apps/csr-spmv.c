// Sparse matrix-vector product in compressed sparse row (CSR) form, the
// scalar kernel of SHOC's Spmv benchmark: each GPU thread multiplies one row,
// whose nonzeros lie from RowDelimiters[Row] up to RowDelimiters[Row + 1].
// Written from scratch for this test.
//
// RUN: %inputgen-gpu-build spmv -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=2 --num-threads=4 --objects-per-thread=7 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.generate --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.again --num-teams=2 --num-threads=4 --objects-per-thread=7
// RUN: cmp %t.inputgen %t.again
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Each thread's result for seed 0, as generated and replayed. The values are
// what seed 0 gives, not derived by hand.
//
// GENERATE: {{^}}result[0] = 36{{$}}
// GENERATE-NEXT: {{^}}result[1] = 0{{$}}
// GENERATE-NEXT: {{^}}result[2] = 0{{$}}
// GENERATE-NEXT: {{^}}result[3] = 0{{$}}
// GENERATE-NEXT: {{^}}result[4] = -125{{$}}
// GENERATE-NEXT: {{^}}result[5] = 1{{$}}
// GENERATE-NEXT: {{^}}result[6] = -60{{$}}
// GENERATE-NEXT: {{^}}result[7] = 56{{$}}
//
// REPLAY: {{^}}replay result[0] = 36{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = -125{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = 1{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = -60{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = 56{{$}}

#include "gpu-thread-id.h"

#define THREADS_PER_TEAM 4

// The entry function: writes this thread's row of the product to Out and
// returns it, truncated.
long spmv(const double *Values, const int *Columns, const int *RowDelimiters,
          int Dim, const double *Vector, double *Out) {
  long Row = GPU_TEAM_ID() * THREADS_PER_TEAM + GPU_THREAD_ID();
  if (Row >= Dim)
    return 0;
  double Sum = 0;
  int Start = RowDelimiters[Row];
  int End = RowDelimiters[Row + 1];
  for (int J = Start; J < End; ++J) {
    int Column = Columns[J];
    Sum += Values[J] * Vector[Column];
  }
  Out[Row] = Sum;
  return (long)Sum;
}
