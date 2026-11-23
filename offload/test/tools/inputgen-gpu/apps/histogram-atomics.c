// A histogram of floating-point samples, as in the Algorithm HISTOGRAM kernel
// of the RAJA Performance Suite, counted two ways from the same shared samples
// by two teams of 128 threads: into team-private __shared__ bins, which the
// kernel zeroes, merged into one set of global bins with atomic adds after a
// barrier, and directly into a second set of global bins with atomic adds.
// The only integer inputs are the global bins, which start at 0
// (--int-min=0 --int-max=0). Both sets of bins end with the same bytes; thread
// B < 9 of each team returns its team's count in bin B, so each team's counts
// add up to its 128 samples, over more than one bin. The samples drawn at -O0
// and -O2 differ, as the loads' hints do. Written from scratch for this test.
// The RAJA Performance Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build histogram -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --num-teams=2 --num-threads=128 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build histogram -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --num-teams=2 --num-threads=128 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: cmp %t.O0.gen %t.O0.rep
// RUN: cmp %t.O0.gen %t.O0.chk
// RUN: cmp %t.O2.gen %t.O2.rep
// RUN: cmp %t.O2.gen %t.O2.chk
// RUN: FileCheck %s < %t.O0.gen
// RUN: awk -F' = ' '/^result\[[0-8]\] /{a+=$2; if ($2 > 0) n++} /^result\[(12[89]|13[0-6])\] /{b+=$2} END{exit !(a == 128 && b == 128 && n > 1)}' %t.O0.gen
// RUN: awk -F' = ' '/^result\[[0-8]\] /{a+=$2; if ($2 > 0) n++} /^result\[(12[89]|13[0-6])\] /{b+=$2} END{exit !(a == 128 && b == 128 && n > 1)}' %t.O2.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// The two sets of bins have the same bytes.
// CHECK: {{^}}object args+8 = [[BINS:0x[0-9a-f]+]]{{$}}
// CHECK-NEXT: {{^}}object args+16 = [[BINS]]{{$}}

#include "gpu-thread-id.h"

#define TEAM 128
#define BINS 9

static __attribute__((address_space(3), loader_uninitialized)) unsigned
    Local[BINS];

static int binOf(float Sample) {
  int Bin = (int)(Sample + 16) / 4;
  return Bin < 0 ? 0 : Bin >= BINS ? BINS - 1 : Bin;
}

unsigned histogram(const float *Samples, unsigned *Merged, unsigned *Direct) {
  long Thread = GPU_THREAD_ID();
  if (Thread < BINS)
    Local[Thread] = 0;
  GPU_TEAM_BARRIER();
  int Bin = binOf(Samples[GPU_TEAM_ID() * TEAM + Thread]);
  __atomic_fetch_add((__attribute__((address_space(3))) unsigned *)&Local[Bin],
                     1, __ATOMIC_RELAXED);
  __atomic_fetch_add(&Direct[Bin], 1, __ATOMIC_RELAXED);
  GPU_TEAM_BARRIER();
  if (Thread >= BINS)
    return 0;
  __atomic_fetch_add(&Merged[Thread], Local[Thread], __ATOMIC_RELAXED);
  return Local[Thread];
}
