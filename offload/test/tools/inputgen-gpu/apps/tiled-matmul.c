// A matrix product through __shared__ tiles, as in the Basic MAT_MAT_SHARED
// kernel of the RAJA Performance Suite: C = Scale * A * B for 32 x 32 integer
// matrices every thread shares. Four teams of 256 threads each compute one
// 16 x 16 tile of C, loading tiles of A and B into __shared__ memory between
// barriers; each thread also takes its element directly from A and B, and its
// neighbour's, which it reads back from C after a barrier. It returns its tiled
// element, or -1 if it differs from the direct one or C holds anything else for
// the neighbour. Written from scratch for this test.
// The RAJA Performance Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build matmul -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --object-bytes=4096 --num-teams=4 --num-threads=256 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build matmul -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --object-bytes=4096 --num-teams=4 --num-threads=256 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: cmp %t.O0.gen %t.O0.rep
// RUN: cmp %t.O0.gen %t.O0.chk
// RUN: cmp %t.O2.gen %t.O2.rep
// RUN: cmp %t.O2.gen %t.O2.chk
// RUN: cmp %t.O0.gen %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK-COUNT-1024: {{^}}result[{{[0-9]+}}] = {{[0-9]+}}{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}

#include "gpu-thread-id.h"

#define N 32
#define TILE 16

static __attribute__((address_space(3), loader_uninitialized)) int
    As[TILE][TILE];
static __attribute__((address_space(3), loader_uninitialized)) int
    Bs[TILE][TILE];

int matmul(const int *A, const int *B, int *C, int Scale) {
  long Team = GPU_TEAM_ID(), Thread = GPU_THREAD_ID();
  long Tx = Thread % TILE, Ty = Thread / TILE;
  long Row = (Team / 2) * TILE + Ty, Col = (Team % 2) * TILE + Tx;
  int Sum = 0;
  for (int K = 0; K < N; K += TILE) {
    As[Ty][Tx] = A[Row * N + K + Tx];
    Bs[Ty][Tx] = B[(K + Ty) * N + Col];
    GPU_TEAM_BARRIER();
    for (int I = 0; I < TILE; ++I)
      Sum += As[Ty][I] * Bs[I][Tx];
    GPU_TEAM_BARRIER();
  }
  int Direct = 0, Neighbour = 0;
  for (int K = 0; K < N; ++K) {
    Direct += A[Row * N + K] * B[K * N + Col];
    Neighbour += A[Row * N + K] * B[K * N + (Col ^ 1)];
  }
  C[Row * N + Col] = Scale * Sum;
  GPU_TEAM_BARRIER();
  int Ok = Sum == Direct && C[Row * N + (Col ^ 1)] == Scale * Neighbour;
  return Ok ? Scale * Sum : -1;
}
