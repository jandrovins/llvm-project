// Instrumented accesses on both sides of team barriers, in a launch of two
// teams of two warps each. Every thread reads a pointer field of its argument
// and an input cell through it, stages the cell in the kernel's own shared
// memory with its linear thread index, and takes a cell from the other warp
// after a barrier. Removing the expected writer's index from the output must
// recover an input cell (0 through 16) in all 128 lanes.
//
// The launch completes in every mode, and generate, native replay and checked
// replay of one record give every thread the same result. The cells' values
// are not pinned: only that the three modes agree on them.
//
// RUN: %inputgen-gpu-build team_exchange -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --seed=0 --num-teams=2 --num-threads=64 --inputgen-data=%t.o0.record > %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.chk
// RUN: FileCheck %s --check-prefix=GEN < %t.o0.gen
// RUN: grep '^result\[' %t.o0.gen > %t.o0.gen.results
// RUN: grep '^replay result\[' %t.o0.rep | sed -e 's/^replay //' > %t.o0.rep.results
// RUN: grep '^replay result\[' %t.o0.chk | sed -e 's/^replay //' > %t.o0.chk.results
// RUN: cmp %t.o0.gen.results %t.o0.rep.results
// RUN: cmp %t.o0.gen.results %t.o0.chk.results
//
// RUN: %inputgen-gpu-build team_exchange -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --seed=0 --num-teams=2 --num-threads=64 --inputgen-data=%t.o2.record > %t.o2.gen
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.chk
// RUN: FileCheck %s --check-prefix=GEN < %t.o2.gen
// RUN: grep '^result\[' %t.o2.gen > %t.o2.gen.results
// RUN: grep '^replay result\[' %t.o2.rep | sed -e 's/^replay //' > %t.o2.rep.results
// RUN: grep '^replay result\[' %t.o2.chk | sed -e 's/^replay //' > %t.o2.chk.results
// RUN: cmp %t.o2.gen.results %t.o2.rep.results
// RUN: cmp %t.o2.gen.results %t.o2.chk.results
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GEN-COUNT-128: {{^result\[[0-9]+\] = ([0-9]|1[0-6])$}}
// GEN-NOT: {{^}}result[

#include "../apps/gpu-thread-id.h"

#define TEAM 64

struct Grid {
  const int *Cells;
  volatile int *Out;
};

static __attribute__((address_space(3), loader_uninitialized)) int Stage[TEAM];

long team_exchange(struct Grid *G) {
  long Team = GPU_TEAM_ID(), Thread = GPU_THREAD_ID();
  long Index = Team * TEAM + Thread;
  const int *Cells = G->Cells;
  Stage[Thread] = 1000 * Index + Cells[Thread % 8];
  GPU_TEAM_BARRIER();
  long Peer = Thread ^ (TEAM / 2);
  int Neighbour = Stage[Peer];
  GPU_TEAM_BARRIER();
  G->Out[Index] = Neighbour;
  return G->Out[Index] - 1000 * (Team * TEAM + Peer);
}
