// Every team first reads the pointer field Q[0]. After the team barrier, even
// lanes read it again while odd lanes first-touch the pointer field Q[1] at the
// same load site. Checked replay restores scalar marks but leaves a pointer
// field unseen, so this is the case that mixes first and repeat touches there.
// Volatile keeps the second load in both optimized images.
// RUN: %inputgen-gpu-build mixedptr -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=42 --int-max=42 --num-teams=2 --num-threads=64 --inputgen-data=%t.o0.record %t.o0.generate | grep -v '^serialized' > %t.o0.gen
// RUN: %inputgen-gpu replay --inputgen-data=%t.o0.record %t.o0.replay | sed 's/^replay //' > %t.o0.rep
// RUN: %inputgen-gpu replay-checked --inputgen-data=%t.o0.record %t.o0.generate | sed 's/^replay //' > %t.o0.chk
// RUN: cmp %t.o0.gen %t.o0.rep
// RUN: cmp %t.o0.gen %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: %inputgen-gpu-build mixedptr -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=42 --int-max=42 --num-teams=2 --num-threads=64 --inputgen-data=%t.o2.record %t.o2.generate | grep -v '^serialized' > %t.o2.gen
// RUN: %inputgen-gpu replay --inputgen-data=%t.o2.record %t.o2.replay | sed 's/^replay //' > %t.o2.rep
// RUN: %inputgen-gpu replay-checked --inputgen-data=%t.o2.record %t.o2.generate | sed 's/^replay //' > %t.o2.chk
// RUN: cmp %t.o2.gen %t.o2.rep
// RUN: cmp %t.o2.gen %t.o2.chk
// RUN: FileCheck %s < %t.o2.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// CHECK-COUNT-128: {{^}}result[{{[0-9]+}}] = 42{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NOT: object

#include "../apps/gpu-thread-id.h"

int mixedptr(const int *const volatile *Q) {
  long I = GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID();
  const int *First = Q[0];
  int Value = First[0];
  GPU_TEAM_BARRIER();
  const int *Second = Q[(I & 1) ? 1 : 0];
  return Value == 42 ? Second[0] : -1;
}
