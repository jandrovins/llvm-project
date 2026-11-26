// Thread 0 writes past a shared object's 1024 bytes while the other threads of
// two teams read it: the object grows in the launch, with no second run, and
// the record replays to the same results in both replays.
// RUN: %inputgen-gpu-build grow -O2 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=2 --num-threads=64 --inputgen-data=%t.record 2> %t.err | grep -v '^serialized' > %t.gen
// RUN: not grep 'generating again' %t.err
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | sed -e 's/^replay //' > %t.rep
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record | sed -e 's/^replay //' > %t.chk
// RUN: cmp %t.gen %t.rep
// RUN: cmp %t.gen %t.chk
// RUN: FileCheck %s < %t.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}result[127] = {{[0-9]+}}{{$}}

#include "apps/gpu-thread-id.h"

int grow(int *P) {
  long I = GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID();
  if (I == 0)
    P[300] = 5;
  return P[I];
}
