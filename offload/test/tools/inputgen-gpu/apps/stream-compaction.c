// Stream compaction with warp-aggregated slots, a generic algorithm: two teams
// of 128 threads, an item each; the odd items are copied into their team's
// region of a shared output. In each warp or wavefront a ballot finds
// the lanes that copy, the lowest of them takes as many slots as there are
// such lanes from a __shared__ counter the kernel zeroes, and a shuffle hands
// the first slot to the others, each of which takes the slot of its rank among
// them (a population count).
//
// Which warp gets the first slots varies from run to run, and with it the
// order of the items in a region, so the output's digest is left out of the
// comparisons. Observables: thread 0 of each team returns the team's count of
// copied items, or -12345 unless its region holds exactly the copied items
// (their count and their sum); thread 1 the sum of the items copied; every
// other thread its item if it was copied, else 0. Items are integers in
// [-100, 100]; the predicate is not a comparison, whose constant the items
// would be drawn around. Written from scratch for this test.
// RUN: %inputgen-gpu-build compact -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=-100 --int-max=100 --num-teams=2 --num-threads=128 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build compact -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=-100 --int-max=100 --num-teams=2 --num-threads=128 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: awk -v Sums="" -v Objects="args+8" -f %S/../Inputs/team-sums.awk %t.O0.gen > %t.O0.gen.f
// RUN: awk -v Sums="" -v Objects="args+8" -f %S/../Inputs/team-sums.awk %t.O0.rep > %t.O0.rep.f
// RUN: awk -v Sums="" -v Objects="args+8" -f %S/../Inputs/team-sums.awk %t.O0.chk > %t.O0.chk.f
// RUN: awk -v Sums="" -v Objects="args+8" -f %S/../Inputs/team-sums.awk %t.O2.gen > %t.O2.gen.f
// RUN: awk -v Sums="" -v Objects="args+8" -f %S/../Inputs/team-sums.awk %t.O2.rep > %t.O2.rep.f
// RUN: awk -v Sums="" -v Objects="args+8" -f %S/../Inputs/team-sums.awk %t.O2.chk > %t.O2.chk.f
// RUN: cmp %t.O0.gen.f %t.O0.rep.f
// RUN: cmp %t.O0.gen.f %t.O0.chk.f
// RUN: cmp %t.O2.gen.f %t.O2.rep.f
// RUN: cmp %t.O2.gen.f %t.O2.chk.f
// RUN: cmp %t.O0.gen.f %t.O2.gen.f
// RUN: not grep -- '= -12345$' %t.O0.gen %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen.f
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}result[0] = {{[1-9][0-9]*}}{{$}}
// CHECK: {{^}}result[128] = {{[1-9][0-9]*}}{{$}}
// CHECK: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NOT: object

#include "gpu-thread-id.h"

#define TEAM 128

static __attribute__((address_space(3), loader_uninitialized)) int Slots;
static __attribute__((address_space(3), loader_uninitialized)) int Sum;

int compact(const int *In, int *Out) {
  long Thread = GPU_THREAD_ID(), Team = GPU_TEAM_ID();
  long I = Team * TEAM + Thread;
  int *Region = Out + Team * TEAM;
  if (Thread == 0) {
    Slots = 0;
    Sum = 0;
  }
  GPU_TEAM_BARRIER();
  int Item = In[I], Copy = Item & 1;
  unsigned long long Copying = GPU_BALLOT(Copy);
  int Lane = GPU_LANE_ID();
  int Leader = Copying ? __builtin_ctzll(Copying) : 0;
  int First = 0;
  if (Lane == Leader && Copying)
    First = __atomic_fetch_add(
        (__attribute__((address_space(3))) int *)&Slots,
        __builtin_popcountll(Copying), __ATOMIC_RELAXED);
  First = GPU_SHFL_IDX(First, Leader);
  if (Copy) {
    int Rank = __builtin_popcountll(Copying & ((1ull << Lane) - 1));
    Region[First + Rank] = Item;
    __atomic_fetch_add((__attribute__((address_space(3))) int *)&Sum, Item,
                       __ATOMIC_RELAXED);
  }
  GPU_TEAM_BARRIER();
  if (Thread == 0) {
    int InRegion = 0;
    for (int S = 0; S < Slots; ++S)
      InRegion += Region[S];
    return InRegion == Sum ? Slots : -12345;
  }
  if (Thread == 1)
    return Sum;
  return Copy ? Item : 0;
}
