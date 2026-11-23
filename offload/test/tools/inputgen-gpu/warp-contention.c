// Every lane of four warps first-touches one object at once and adds to one
// counter in it. The runtime's lock lets the lanes of a warp take turns, so no
// lane spins while a lane of its own warp holds the lock: a lock taken with a
// plain spin, in which the winning lane leaves the loop to do its work, would
// hang here on hardware that runs a warp in lockstep (AMDGPU, NVIDIA before
// Volta), since the lanes still spinning keep the winner from running on. The
// RTX GPU this runs on schedules lanes independently, so the turn loop's shape
// is checked in lock-shape.c; this checks the result: every lane reads one
// value, and the modes of one record agree on the counter's final bytes.
// RUN: %inputgen-gpu-build contend -O2 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=2 --num-threads=128 --inputgen-data=%t.record > %t.gen
// RUN: FileCheck %s < %t.gen
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | sed -e 's/^replay //' > %t.rep
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record | sed -e 's/^replay //' > %t.chk
// RUN: grep -v '^serialized' %t.gen > %t.gen.lines
// RUN: cmp %t.gen.lines %t.rep
// RUN: cmp %t.gen.lines %t.chk
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}result[0] = [[V:[0-9]+]]{{$}}
// CHECK-COUNT-255: {{^}}result[{{[0-9]+}}] = [[V]]{{$}}

int contend(int *P) {
  int V = P[0];
  __atomic_fetch_add(&P[1], 1, __ATOMIC_RELAXED);
  return V;
}
