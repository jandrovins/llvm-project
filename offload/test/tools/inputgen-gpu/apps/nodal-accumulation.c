// Accumulating a zone's value onto its 8 corner nodes, a staple of hydrodynamics
// proxy applications, here in the style of a GPU kernel where each thread selects
// its zone from its hardware IDs. Written from scratch for this test.
//
// RUN: %inputgen-gpu-build accumulate -O0 %s %t
// RUN: %inputgen-gpu generate %t.image --num-teams=3 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.image --num-threads=1 | FileCheck --check-prefix=REPLAY %s
// RUN: %not %inputgen-gpu generate %t.image --inputgen-data %t.capacity --num-teams=1 --num-threads=1 --objects-per-thread=3 2>&1 | FileCheck --check-prefix=CAPACITY %s
// RUN: %not %inputgen-gpu generate %t.image --inputgen-data %t.bounds --num-teams=1 --num-threads=1 --object-bytes=128 2>&1 | FileCheck --check-prefix=BOUNDS %s
//
// RUN: %inputgen-gpu-build accumulate -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.image --num-teams=3 --num-threads=4 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.o2.image --num-threads=1 | FileCheck --check-prefix=REPLAY %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Every generated scalar is 9, so RowStride = PlaneStride = NumZones = 9, and
// each thread with a zone gets node index 9. The 8 corners then reach nodes 9,
// 10, 18 twice, 19 twice, 27, and 28, each starting at 9.0, with a share of
// 0.125 * 9.0 = 1.125. So the singly updated nodes end at 10.125 and the doubly
// updated ones at 11.25, and the 8 reads sum to 4 * 10.125 + 4 * 11.25 = 85.5,
// which is 684 after scaling. Threads 9 and up have no zone and report 0.
//
// The input is overwritten before the launch ends, and a replay that did not
// restore the recorded input would not report 684.
//
// GENERATE:      {{^}}result[0] = 684{{$}}
// GENERATE-NEXT: {{^}}result[1] = 684{{$}}
// GENERATE-NEXT: {{^}}result[2] = 684{{$}}
// GENERATE-NEXT: {{^}}result[3] = 684{{$}}
// GENERATE-NEXT: {{^}}result[4] = 684{{$}}
// GENERATE-NEXT: {{^}}result[5] = 684{{$}}
// GENERATE-NEXT: {{^}}result[6] = 684{{$}}
// GENERATE-NEXT: {{^}}result[7] = 684{{$}}
// GENERATE-NEXT: {{^}}result[8] = 684{{$}}
// GENERATE-NEXT: {{^}}result[9] = 0{{$}}
// GENERATE-NEXT: {{^}}result[10] = 0{{$}}
// GENERATE-NEXT: {{^}}result[11] = 0{{$}}
//
// REPLAY:      {{^}}replay result[0] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[8] = 684{{$}}
// REPLAY-NEXT: {{^}}replay result[9] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[10] = 0{{$}}
// REPLAY-NEXT: {{^}}replay result[11] = 0{{$}}
//
// The 4 objects are the arguments, ZoneValues, Nodes, and ZoneToNode.
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
//
// Node 18 is at offset 144, past the end of a 128-byte object.
// BOUNDS: device GPU thread 0 reported InputGen factory error 3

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
