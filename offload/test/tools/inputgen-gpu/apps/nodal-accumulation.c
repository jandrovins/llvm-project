// Accumulating a zone's value onto its 8 corner nodes, a staple of hydrodynamics
// proxy applications, here in the style of a GPU kernel where each thread selects
// its zone from its hardware IDs. Written from scratch for this test.
//
// RUN: %inputgen-gpu-build accumulate -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=3 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.replay --num-threads=1 | FileCheck --check-prefix=REPLAY %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.capacity --num-teams=1 --num-threads=1 --max-objects=3 2>&1 | FileCheck --check-prefix=CAPACITY %s
// RUN: %inputgen-gpu generate --seed=4 %t.generate --inputgen-data %t.grown --num-teams=1 --num-threads=1 --object-bytes=128 | FileCheck --check-prefix=GROWN %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data %t.grown | FileCheck --check-prefix=GROWN-REPLAY %s
//
// RUN: %inputgen-gpu-build accumulate -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --num-teams=3 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.o2.replay --num-threads=1 | FileCheck --check-prefix=REPLAY %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Every thread shares the strides, the zone count, the zone-to-node map and the
// nodes; zones that share a corner add onto it atomically, since one zone's
// addition may land between another's. A thread reports what it added; a
// thread whose zone is past the zone count reports 0. Generated values can be
// negative.
//
// GENERATE:      {{^}}result[0] = 6{{$}}
// GENERATE-NEXT: {{^}}result[1] = 8{{$}}
// GENERATE-NEXT: {{^}}result[2] = -3{{$}}
// GENERATE-NEXT: {{^}}result[3] = 11{{$}}
// GENERATE-NEXT: {{^}}result[4] = -3{{$}}
// GENERATE-NEXT: {{^}}result[5] = -1{{$}}
// GENERATE-NEXT: {{^}}result[6] = 6{{$}}
// GENERATE-NEXT: {{^}}result[7] = 0{{$}}
// GENERATE-NEXT: {{^}}result[8] = 0{{$}}
// GENERATE-NEXT: {{^}}result[9] = 0{{$}}
// GENERATE-NEXT: {{^}}result[10] = 0{{$}}
// GENERATE-NEXT: {{^}}result[11] = 0{{$}}
//
// REPLAY:      {{^}}replay result[0] = 6{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 8{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = -3{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 11{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = -3{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = -1{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = 6{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[8] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[9] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[10] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[11] = 0{{$}}
//
// The 4 objects are the arguments, ZoneValues, Nodes, and ZoneToNode.
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
//
// With seed 4, thread 0 reaches a node past the end of a 128-byte object, and
// generation runs again with larger objects.
// GROWN: {{^}}result[0] = 15{{$}}
// GROWN-REPLAY: {{^}}replay result[0] = 15{{$}}

#include "gpu-thread-id.h"

// Matches --num-threads in the launches above.
#define THREADS_PER_TEAM 4

static long cornerOf(long Node, int X, int Y, int Z, long RowStride,
                     long PlaneStride) {
  return Node + X + Y * RowStride + Z * PlaneStride;
}

__attribute__((noinline)) static void
addToCorners(double *Nodes, long Node, long RowStride, long PlaneStride,
             double Share) {
  for (int Z = 0; Z < 2; ++Z)
    for (int Y = 0; Y < 2; ++Y)
      for (int X = 0; X < 2; ++X)
        __atomic_fetch_add(
            &Nodes[cornerOf(Node, X, Y, Z, RowStride, PlaneStride)], Share,
            __ATOMIC_RELAXED);
}

// The entry function: adds its zone's value onto the zone's corners, which
// zones of other threads share, and returns what it added.
long accumulate(const double *ZoneValues, double *Nodes, const long *ZoneToNode,
                long RowStride, long PlaneStride, long NumZones) {
  long Zone = GPU_TEAM_ID() * THREADS_PER_TEAM + GPU_THREAD_ID();
  if (Zone >= NumZones)
    return 0;
  long Node = ZoneToNode[Zone];
  double Share = ZoneValues[Node] / 8.0;
  addToCorners(Nodes, Node, RowStride, PlaneStride, Share);
  return (long)(8.0 * Share);
}
