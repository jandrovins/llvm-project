// Zones adding onto shared nodes, as in the Apps NODAL_ACCUMULATION_3D kernel
// of the RAJA Performance Suite: an 8 x 8 x 4 mesh of zones, one per thread of
// two teams of 128, each adding an eighth of its volume to its 8 corner nodes
// with double atomic adds; the two teams' zones meet at the middle plane of
// nodes, which both add onto. Volumes are integers of at most 64 in magnitude
// and each contribution is a multiple of 1/16, so every sum is exact in
// double whatever the order of the adds. The nodes and the done counter (a
// double, so the floating-point range starts it at 0 with the nodes:
// --float-min=0 --float-max=0) start at 0.
//
// Observables: the nodes' digest, the same in the three modes of one record;
// thread 0 of each team returns 8 times its team's contributions, and thread 1
// of the last team to finish the sum over every node, which must be the sum of
// the two (conservation, Inputs/last-team.awk). Every other thread returns its
// zone's volume. Written from scratch for this test.
// The RAJA Performance Suite: BSD 3-Clause license, which allows a rewrite.
// RUN: %inputgen-gpu-build nodal -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=-64 --int-max=64 --float-min=0 --float-max=0 --num-teams=2 --num-threads=128 --object-bytes=4096 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build nodal -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=-64 --int-max=64 --float-min=0 --float-max=0 --num-teams=2 --num-threads=128 --object-bytes=4096 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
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
// RUN: FileCheck %s < %t.O0.gen.f
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}total = {{-?[0-9.]+}}{{$}}

#include "gpu-thread-id.h"

#define TEAM 128
#define ZX 8
#define ZY 8
#define NX (ZX + 1)
#define NY (ZY + 1)
#define NZ 5

static __attribute__((address_space(3), loader_uninitialized)) unsigned Last;

static double share(int Volume) { return Volume / 16.0; }

double nodal(const int *Volumes, double *Nodes, double *Done) {
  long Thread = GPU_THREAD_ID(), Team = GPU_TEAM_ID();
  long Teams = GPU_NUM_TEAMS(), Zone = Team * TEAM + Thread;
  long I = Zone % ZX, J = Zone / ZX % ZY, K = Zone / (ZX * ZY);
  int Volume = Volumes[Zone];
  double Share = share(Volume);
  for (int C = 0; C < 8; ++C) {
    long Node = (I + (C & 1)) + NX * ((J + (C >> 1 & 1)) + NY * (K + (C >> 2)));
    __atomic_fetch_add(&Nodes[Node], Share, __ATOMIC_RELAXED);
  }
  GPU_TEAM_BARRIER();
  if (Thread == 0) {
    GPU_DEVICE_FENCE();
    Last = __atomic_fetch_add(Done, 1.0, __ATOMIC_ACQ_REL) == Teams - 1;
  }
  GPU_TEAM_BARRIER();
  if (Thread == 0) {
    double Partial = 0;
    for (long Z = Team * TEAM; Z < (Team + 1) * TEAM; ++Z)
      Partial += 8 * share(Volumes[Z]);
    return Partial;
  }
  if (Thread != 1)
    return Volume;
  if (!Last)
    return 0;
  GPU_DEVICE_FENCE();
  double Total = 0;
  for (long N = 0; N < NX * NY * NZ; ++N)
    Total += __atomic_load_n(&Nodes[N], __ATOMIC_RELAXED);
  return Total;
}
