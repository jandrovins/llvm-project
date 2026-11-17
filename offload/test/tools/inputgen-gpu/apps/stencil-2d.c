// A nine-point two-dimensional stencil, the computation of SHOC's Stencil2D
// benchmark: each interior point becomes a weighted sum of itself, its four
// cardinal neighbours and its four diagonal neighbours. The original tiles the
// grid over a two-dimensional launch; here each GPU thread updates one interior
// row of the row-major grid. Written from scratch for this test.
//
// RUN: %inputgen-gpu-build stencil -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=2 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.generate --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.again --num-teams=2 --num-threads=4
// RUN: cmp %t.inputgen %t.again
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Each thread's result for seed 0, as generated and replayed. The values are
// what seed 0 gives, not derived by hand.
//
// GENERATE: {{^}}result[0] = 433.359375{{$}}
// GENERATE-NEXT: {{^}}result[1] = -188.66015625{{$}}
// GENERATE-NEXT: {{^}}result[2] = 664.6796875{{$}}
// GENERATE-NEXT: {{^}}result[3] = 397.2109375{{$}}
// GENERATE-NEXT: {{^}}result[4] = -560.70703125{{$}}
// GENERATE-NEXT: {{^}}result[5] = 668.9765625{{$}}
// GENERATE-NEXT: {{^}}result[6] = -160.17578125{{$}}
// GENERATE-NEXT: {{^}}result[7] = -394.1328125{{$}}
//
// REPLAY: {{^}}replay result[0] = 433.359375{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = -188.66015625{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 664.6796875{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 397.2109375{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = -560.70703125{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = 668.9765625{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = -160.17578125{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = -394.1328125{{$}}

#include "gpu-thread-id.h"

#define THREADS_PER_TEAM 4

// The entry function: updates interior row GPU-thread-index + 1 of Data into
// NewData and returns the row's sum.
double stencil(const double *Data, double *NewData, int Rows, int Columns,
               double Center, double Cardinal, double Diagonal) {
  long Row = GPU_TEAM_ID() * THREADS_PER_TEAM + GPU_THREAD_ID() + 1;
  if (Row >= Rows - 1)
    return 0;
  double RowSum = 0;
  for (int Column = 1; Column < Columns - 1; ++Column) {
    long Here = Row * Columns + Column;
    double Value =
        Center * Data[Here] +
        Cardinal * (Data[Here - Columns] + Data[Here + Columns] +
                    Data[Here - 1] + Data[Here + 1]) +
        Diagonal * (Data[Here - Columns - 1] + Data[Here - Columns + 1] +
                    Data[Here + Columns - 1] + Data[Here + Columns + 1]);
    NewData[Here] = Value;
    RowSum += Value;
  }
  return RowSum;
}
