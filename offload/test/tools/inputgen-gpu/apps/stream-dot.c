// The triad and dot product of a memory-bandwidth benchmark, as in the
// Basic DAXPY and Stream DOT kernels of the RAJA Performance Suite: two teams
// of 128 threads update a shared vector in place over a grid-stride loop
// (y += a * x, two elements per thread) and take its dot product with x. Each
// team reduces its threads' sums in __shared__ memory; its thread 0 writes the
// team's partial and counts the team as done with a fence and an atomic add,
// and the last team to finish adds every team's partial into the shared total.
// The vector length comes from the launch, so the only integer input is the
// counter, which starts at 0 (--int-min=0 --int-max=0).
//
// Observables: every thread computes, before the update, what its neighbour's
// element will become and reads it back from memory after a barrier, returning
// -12345.5 if it differs, so the in-place writes are checked; thread 0 of each
// team returns its team's partial, nonzero, and thread 1 of the last team the
// total, which must be their sum. Which team finishes last differs from run to
// run, so Inputs/last-team.awk takes the total out before the runs are
// compared. Written from scratch for this test.
// The RAJA Performance Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build stream_dot -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --num-teams=2 --num-threads=128 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build stream_dot -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --num-teams=2 --num-threads=128 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O0.gen > %t.O0.gen.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O0.rep > %t.O0.rep.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O0.chk > %t.O0.chk.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O2.gen > %t.O2.gen.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O2.rep > %t.O2.rep.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -f %S/../Inputs/last-team.awk %t.O2.chk > %t.O2.chk.f
// RUN: cmp %t.O0.gen.f %t.O0.rep.f
// RUN: cmp %t.O0.gen.f %t.O0.chk.f
// RUN: cmp %t.O2.gen.f %t.O2.rep.f
// RUN: cmp %t.O2.gen.f %t.O2.chk.f
// RUN: cmp %t.O0.gen.f %t.O2.gen.f
// RUN: not grep -- '= -12345.5$' %t.O0.gen %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen.f
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+24 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+32 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+40 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}total = {{-?[0-9.e+-]+}}{{$}}

#include "gpu-thread-id.h"

#define TEAM 128
#define FAILED -12345.5

static __attribute__((address_space(3), loader_uninitialized)) double
    Sums[TEAM];
static __attribute__((address_space(3), loader_uninitialized)) unsigned Last;

static double axpy(double A, double X, double Y) { return Y + A * X; }

double stream_dot(double *Y, const double *X, double A, double *Partials,
                  unsigned *Done, double *Dot) {
  long Thread = GPU_THREAD_ID(), Team = GPU_TEAM_ID();
  long Teams = GPU_NUM_TEAMS(), Stride = Teams * TEAM;
  long N = 2 * Stride;
  double Sum = 0;
  int Ok = 1;
  for (long I = Team * TEAM + Thread; I < N; I += Stride) {
    double Expected = axpy(A, X[I ^ 1], Y[I ^ 1]);
    GPU_TEAM_BARRIER();
    Y[I] = axpy(A, X[I], Y[I]);
    Sum += X[I] * Y[I];
    GPU_TEAM_BARRIER();
    Ok &= Y[I ^ 1] == Expected;
  }
  Sums[Thread] = Sum;
  GPU_TEAM_BARRIER();
  for (long Half = TEAM / 2; Half; Half /= 2) {
    if (Thread < Half)
      Sums[Thread] += Sums[Thread + Half];
    GPU_TEAM_BARRIER();
  }
  if (Thread == 0) {
    Partials[Team] = Sums[0];
    GPU_DEVICE_FENCE();
    Last = __atomic_fetch_add(Done, 1, __ATOMIC_ACQ_REL) == Teams - 1;
  }
  GPU_TEAM_BARRIER();
  if (!Ok)
    return FAILED;
  if (Thread == 0)
    return Sums[0];
  if (Thread != 1)
    return 1;
  if (!Last)
    return 0;
  GPU_DEVICE_FENCE();
  double Total = 0;
  for (long T = 0; T < Teams; ++T)
    Total += Partials[T];
  *Dot = Total;
  return Total;
}
