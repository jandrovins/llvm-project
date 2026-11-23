// A work-efficient exclusive scan in place, as in the Algorithm SCAN kernel of
// the RAJA Performance Suite, here the up-sweep and down-sweep of Blelloch's
// scan over each team's 256 elements of a shared global buffer: two teams of
// 128 threads, two elements each, the phases separated by team barriers.
// Thread 0 saves the team's total before the down-sweep. Elements are
// unsigned, so the sums wrap as the scan's do.
//
// Observable: each thread keeps its two elements before the scan and checks,
// after it, that its elements and the next thread's first (or the team's
// total) differ by them, returning its second element, or -1 if not; the
// buffer's digest is the same in the three modes of one record. Written from
// scratch for this test.
// The RAJA Performance Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build scan -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=128 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build scan -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --num-teams=2 --num-threads=128 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: cmp %t.O0.gen %t.O0.rep
// RUN: cmp %t.O0.gen %t.O0.chk
// RUN: cmp %t.O2.gen %t.O2.rep
// RUN: cmp %t.O2.gen %t.O2.chk
// RUN: not grep -- '= -1$' %t.O0.gen %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK-COUNT-256: {{^}}result[{{[0-9]+}}] = {{[0-9]+}}{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}

#include "gpu-thread-id.h"

#define TEAM 128
#define N (2 * TEAM)

long scan(unsigned *Buffer, unsigned *Totals) {
  long T = GPU_THREAD_ID(), Team = GPU_TEAM_ID();
  unsigned *B = Buffer + Team * N;
  unsigned A0 = B[2 * T], A1 = B[2 * T + 1];
  long Offset = 1;
  for (long D = N / 2; D > 0; D /= 2) {
    GPU_TEAM_BARRIER();
    if (T < D)
      B[Offset * (2 * T + 2) - 1] += B[Offset * (2 * T + 1) - 1];
    Offset *= 2;
  }
  GPU_TEAM_BARRIER();
  if (T == 0) {
    Totals[Team] = B[N - 1];
    B[N - 1] = 0;
  }
  for (long D = 1; D < N; D *= 2) {
    Offset /= 2;
    GPU_TEAM_BARRIER();
    if (T < D) {
      long Left = Offset * (2 * T + 1) - 1, Right = Offset * (2 * T + 2) - 1;
      unsigned X = B[Left];
      B[Left] = B[Right];
      B[Right] += X;
    }
  }
  GPU_TEAM_BARRIER();
  unsigned Next = T == TEAM - 1 ? Totals[Team] : B[2 * T + 2];
  int Ok = B[2 * T + 1] - B[2 * T] == A0 && Next - B[2 * T + 1] == A1;
  return Ok ? (long)B[2 * T + 1] : -1;
}
