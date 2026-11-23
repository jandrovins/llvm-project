// A work queue, a generic algorithm: two teams of 128 threads take 1000 items
// one at a time from a shared atomic counter until it passes the last, and
// write twice each item they take to the item's place in a shared output,
// marking the item with an atomic add. Each team counts its items in a
// __shared__ counter the kernel zeroes; the last team to finish (a fence and a
// done counter) checks every item. The counters and marks start at 0
// (--int-min=0 --int-max=0); items are floating point.
//
// Which thread takes which item varies from run to run, and with it each
// team's count, which may be 0 if the other team drains the queue first.
// Observables: thread 1 of the last team returns the number of items marked
// exactly once with their output twice the item, or -12345.5 if any is not; it
// must be 1000 and the sum of the teams' counts, which thread 0 of each team
// returns (Inputs/last-team.awk, which leaves the counts out of the
// comparisons); the output's and the marks' digests are the same in the three
// modes of one record. Written from scratch for this test.
// RUN: %inputgen-gpu-build drain -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --num-teams=2 --num-threads=128 --object-bytes=8192 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build drain -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 --num-teams=2 --num-threads=128 --object-bytes=8192 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: awk -v Partials="0 128" -v Totals="1 129" -v DropPartials=1 -v AllowZero=1 -f %S/../Inputs/last-team.awk %t.O0.gen > %t.O0.gen.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -v DropPartials=1 -v AllowZero=1 -f %S/../Inputs/last-team.awk %t.O0.rep > %t.O0.rep.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -v DropPartials=1 -v AllowZero=1 -f %S/../Inputs/last-team.awk %t.O0.chk > %t.O0.chk.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -v DropPartials=1 -v AllowZero=1 -f %S/../Inputs/last-team.awk %t.O2.gen > %t.O2.gen.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -v DropPartials=1 -v AllowZero=1 -f %S/../Inputs/last-team.awk %t.O2.rep > %t.O2.rep.f
// RUN: awk -v Partials="0 128" -v Totals="1 129" -v DropPartials=1 -v AllowZero=1 -f %S/../Inputs/last-team.awk %t.O2.chk > %t.O2.chk.f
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
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+24 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+32 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}total = 1000{{$}}

#include "gpu-thread-id.h"

#define ITEMS 1000

static __attribute__((address_space(3), loader_uninitialized)) unsigned Taken;
static __attribute__((address_space(3), loader_uninitialized)) unsigned Last;

double drain(unsigned *Next, const double *Items, double *Out,
             unsigned *Marks, unsigned *Done) {
  long Thread = GPU_THREAD_ID();
  long Teams = GPU_NUM_TEAMS();
  if (Thread == 0)
    Taken = 0;
  GPU_TEAM_BARRIER();
  for (;;) {
    unsigned K = __atomic_fetch_add(Next, 1, __ATOMIC_RELAXED);
    if (K >= ITEMS)
      break;
    Out[K] = 2 * Items[K];
    __atomic_fetch_add(&Marks[K], 1, __ATOMIC_RELAXED);
    __atomic_fetch_add((__attribute__((address_space(3))) unsigned *)&Taken, 1,
                       __ATOMIC_RELAXED);
  }
  GPU_TEAM_BARRIER();
  if (Thread == 0) {
    GPU_DEVICE_FENCE();
    Last = __atomic_fetch_add(Done, 1, __ATOMIC_ACQ_REL) == Teams - 1;
  }
  GPU_TEAM_BARRIER();
  if (Thread == 0)
    return Taken;
  if (Thread != 1)
    return 1;
  if (!Last)
    return 0;
  GPU_DEVICE_FENCE();
  unsigned Count = 0;
  for (unsigned K = 0; K < ITEMS; ++K) {
    if (__atomic_load_n(&Marks[K], __ATOMIC_RELAXED) != 1 ||
        Out[K] != 2 * Items[K])
      return -12345.5;
    ++Count;
  }
  return Count;
}
