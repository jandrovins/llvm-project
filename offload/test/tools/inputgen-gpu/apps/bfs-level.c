// One level of a breadth-first search, as in the top-down step of the BFS
// kernel of the GAP Benchmark Suite: two teams of 128 threads, a vertex each,
// over a graph in compressed sparse row form held by a struct with pointers to
// its row bounds, its columns and its visited flags, which every thread
// shares. A vertex whose level is 1 is in the frontier; for each of its edges
// it claims the neighbour with a compare-and-swap of the neighbour's visited
// flag from 0 to 2, and for each claim adds 1 and the neighbour's id to its
// team's __shared__ counters, which the kernel zeroes, and sets a shared
// "changed" flag with a relaxed atomic store. Each team's leader writes the
// team's counters to a shared array after a barrier.
//
// Integers lie in [0, 3], so a flag drew 0, and its claim can succeed, about a
// time in four; the drawn flags are pinned by the record. Columns hold the
// distance from the vertex to its neighbour, minus one, so the neighbours
// spread over the graph. Which team claims a vertex, when two frontier
// vertices share a neighbour, varies from run to run; whether it is claimed
// does not. Observables: the visited flags' and the changed flag's digests,
// the same in the three modes of one record; the sum over the teams of the
// claims and of the claimed ids, nonzero and the same in every run
// (Inputs/team-sums.awk), with the array of the teams' counters left out.
// Every other thread returns its edge count if it is in the frontier, else
// -1. Written from scratch for this test.
// The GAP Benchmark Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build bfs_level -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=3 --num-teams=2 --num-threads=128 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build bfs_level -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=3 --num-teams=2 --num-threads=128 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: awk -v Sums="0 128;1 129" -v Objects="args+24" -f %S/../Inputs/team-sums.awk %t.O0.gen > %t.O0.gen.f
// RUN: awk -v Sums="0 128;1 129" -v Objects="args+24" -f %S/../Inputs/team-sums.awk %t.O0.rep > %t.O0.rep.f
// RUN: awk -v Sums="0 128;1 129" -v Objects="args+24" -f %S/../Inputs/team-sums.awk %t.O0.chk > %t.O0.chk.f
// RUN: awk -v Sums="0 128;1 129" -v Objects="args+24" -f %S/../Inputs/team-sums.awk %t.O2.gen > %t.O2.gen.f
// RUN: awk -v Sums="0 128;1 129" -v Objects="args+24" -f %S/../Inputs/team-sums.awk %t.O2.rep > %t.O2.rep.f
// RUN: awk -v Sums="0 128;1 129" -v Objects="args+24" -f %S/../Inputs/team-sums.awk %t.O2.chk > %t.O2.chk.f
// RUN: cmp %t.O0.gen.f %t.O0.rep.f
// RUN: cmp %t.O0.gen.f %t.O0.chk.f
// RUN: cmp %t.O2.gen.f %t.O2.rep.f
// RUN: cmp %t.O2.gen.f %t.O2.chk.f
// RUN: FileCheck %s < %t.O0.gen.f
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}sum 0 128 = {{[1-9][0-9]*}}{{$}}
// CHECK-NEXT: {{^}}sum 1 129 = {{[1-9][0-9]*}}{{$}}

#include "gpu-thread-id.h"

#define TEAM 128

struct Graph {
  const int *RowBounds;
  const int *Columns;
  int *Visited;
};

static __attribute__((address_space(3), loader_uninitialized)) int Claimed;
static __attribute__((address_space(3), loader_uninitialized)) int Ids;

int bfs_level(const struct Graph *G, const int *Level, int *Changed,
              int *Counts) {
  long Thread = GPU_THREAD_ID(), Team = GPU_TEAM_ID();
  long Vertices = GPU_NUM_TEAMS() * TEAM, V = Team * TEAM + Thread;
  if (Thread == 0) {
    Claimed = 0;
    Ids = 0;
  }
  GPU_TEAM_BARRIER();
  int Edges = -1;
  if (Level[V] == 1) {
    Edges = 0;
    for (int E = G->RowBounds[V]; E < G->RowBounds[V + 1]; ++E, ++Edges) {
      long N = (V + 1 + G->Columns[E]) % Vertices;
      int Expected = 0;
      if (__atomic_compare_exchange_n(&G->Visited[N], &Expected, 2, 0,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        __atomic_fetch_add((__attribute__((address_space(3))) int *)&Claimed,
                           1, __ATOMIC_RELAXED);
        __atomic_fetch_add((__attribute__((address_space(3))) int *)&Ids,
                           (int)N, __ATOMIC_RELAXED);
        __atomic_store_n(Changed, 1, __ATOMIC_RELAXED);
      }
    }
  }
  GPU_TEAM_BARRIER();
  if (Thread == 0) {
    Counts[2 * Team] = Claimed;
    Counts[2 * Team + 1] = Ids;
    return Claimed;
  }
  return Thread == 1 ? Ids : Edges;
}
