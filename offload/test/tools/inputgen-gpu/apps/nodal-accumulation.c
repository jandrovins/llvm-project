// Accumulating a zone's value onto its 8 corner nodes, a staple of hydrodynamics
// proxy applications, here in the style of a GPU kernel where each thread selects
// its zone from its hardware IDs. Written from scratch for this test.
//
// RUN: %inputgen-gpu-build accumulate -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=3 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.replay --num-threads=1 | FileCheck --check-prefix=REPLAY %s
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.capacity --num-teams=1 --num-threads=1 --objects-per-thread=3 2>&1 | FileCheck --check-prefix=CAPACITY %s
// RUN: %inputgen-gpu generate --seed=4 %t.generate --inputgen-data %t.grown --num-teams=1 --num-threads=1 --object-bytes=128 | FileCheck --check-prefix=GROWN %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data %t.grown | FileCheck --check-prefix=GROWN-REPLAY %s
//
// RUN: %inputgen-gpu-build accumulate -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --num-teams=3 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.o2.replay --num-threads=1 | FileCheck --check-prefix=REPLAY %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Each thread generates its own strides, zone count and node index from its
// seed, so each sums different nodes. With seed 0, threads 1, 2 and 7 to 10 get
// a zone count no larger than their zone, so they have no zone and report 0.
// The strides and node indices reach indices, so they take values from 0 to 8.
// Generated values can be negative, and so can a sum.
//
// The input is overwritten before the launch ends, and a replay that did not
// restore the recorded input would not report the same values.
//
// GENERATE:      {{^}}result[0] = -131{{$}}
// GENERATE-NEXT: {{^}}result[1] = 0{{$}}
// GENERATE-NEXT: {{^}}result[2] = 0{{$}}
// GENERATE-NEXT: {{^}}result[3] = 369{{$}}
// GENERATE-NEXT: {{^}}result[4] = -122{{$}}
// GENERATE-NEXT: {{^}}result[5] = 423{{$}}
// GENERATE-NEXT: {{^}}result[6] = 80{{$}}
// GENERATE-NEXT: {{^}}result[7] = 0{{$}}
// GENERATE-NEXT: {{^}}result[8] = 0{{$}}
// GENERATE-NEXT: {{^}}result[9] = 0{{$}}
// GENERATE-NEXT: {{^}}result[10] = 0{{$}}
// GENERATE-NEXT: {{^}}result[11] = 30{{$}}
//
// REPLAY:      {{^}}replay result[0] = -131{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 369{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = -122{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = 423{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = 80{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[8] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[9] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[10] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[11] = 30{{$}}
//
// The 4 objects are the arguments, ZoneValues, Nodes, and ZoneToNode.
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
//
// With seed 4, thread 0 reaches a node past the end of a 128-byte object, which
// grows it.
// GROWN: {{^}}result[0] = -173{{$}}
// GROWN-REPLAY: {{^}}replay result[0] = -173{{$}}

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
        Nodes[cornerOf(Node, X, Y, Z, RowStride, PlaneStride)] += Share;
}

static double sumCorners(const double *Nodes, long Node, long RowStride,
                         long PlaneStride) {
  double Sum = 0.0;
  for (int Z = 0; Z < 2; ++Z)
    for (int Y = 0; Y < 2; ++Y)
      for (int X = 0; X < 2; ++X)
        Sum += Nodes[cornerOf(Node, X, Y, Z, RowStride, PlaneStride)];
  return Sum;
}

// The entry function.
long accumulate(const double *ZoneValues, double *Nodes, const long *ZoneToNode,
                long RowStride, long PlaneStride, long NumZones) {
  long Zone = GPU_TEAM_ID() * THREADS_PER_TEAM + GPU_THREAD_ID();
  if (Zone >= NumZones)
    return 0;
  long Node = ZoneToNode[Zone];
  addToCorners(Nodes, Node, RowStride, PlaneStride,
               ZoneValues[Node] / 8.0);
  return (long)(8.0 * sumCorners(Nodes, Node, RowStride, PlaneStride));
}
