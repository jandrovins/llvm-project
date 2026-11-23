// A two-dimensional Jacobi sweep, as in the Polybench JACOBI_2D kernel of the
// RAJA Performance Suite: each of two teams of 256 threads owns a 16 x 16 grid
// of a shared array, writes the five-point average of each interior point into
// a second array, then, after a barrier, copies it back in place, so a point's
// new value depends on its neighbours' old ones, read before any is
// overwritten.
//
// Observable: every thread computes, before the sweep, what its neighbour's
// point will become, and after a second barrier reads it back from the grid,
// returning it, or -12345.5 if it differs, so both arrays' writes are checked.
// Written from scratch for this test.
// The RAJA Performance Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build jacobi -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=256 --object-bytes=4096 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build jacobi -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=256 --object-bytes=4096 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: cmp %t.O0.gen %t.O0.rep
// RUN: cmp %t.O0.gen %t.O0.chk
// RUN: cmp %t.O2.gen %t.O2.rep
// RUN: cmp %t.O2.gen %t.O2.chk
// RUN: not grep -- '= -12345.5$' %t.O0.gen %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK-COUNT-512: {{^}}result[{{[0-9]+}}] = {{-?[0-9.e+-]+|-?inf|-?nan}}{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}

#include "gpu-thread-id.h"

#define SIDE 16
#define FAILED -12345.5

static int interior(long P) {
  long I = P / SIDE, J = P % SIDE;
  return I > 0 && J > 0 && I < SIDE - 1 && J < SIDE - 1;
}

static double average(const double *G, long P) {
  return 0.2 * (G[P] + G[P - SIDE] + G[P + SIDE] + G[P - 1] + G[P + 1]);
}

double jacobi(double *A, double *B) {
  long P = GPU_THREAD_ID(), Neighbour = P ^ 1;
  double *Grid = A + GPU_TEAM_ID() * SIDE * SIDE;
  double *Next = B + GPU_TEAM_ID() * SIDE * SIDE;
  double Expected =
      interior(Neighbour) ? average(Grid, Neighbour) : Grid[Neighbour];
  if (interior(P))
    Next[P] = average(Grid, P);
  GPU_TEAM_BARRIER();
  if (interior(P))
    Grid[P] = Next[P];
  GPU_TEAM_BARRIER();
  double Value = Grid[Neighbour];
  return Value == Expected ? Value : FAILED;
}
