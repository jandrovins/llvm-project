// Every mode prints a digest of each object's final bytes after the results,
// named by the object's path from the arguments, so a kernel that returns
// nothing can be compared across the modes of one record. Two teams of 64
// threads each write their own element of one output buffer from one input
// buffer; generate, native replay and checked replay give the same lines, at
// -O0 and -O2. A kernel that leaves the output alone gives another digest for
// it, and the same for the input.
// RUN: %inputgen-gpu-build fill -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --num-teams=2 --num-threads=64 --inputgen-data=%t.o0.record | grep '^object' > %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | grep '^object' > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | grep '^object' > %t.o0.chk
// RUN: cmp %t.o0.gen %t.o0.rep
// RUN: cmp %t.o0.gen %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: %inputgen-gpu-build fill -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --num-teams=2 --num-threads=64 --inputgen-data=%t.o2.record | grep '^object' > %t.o2.gen
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | grep '^object' > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | grep '^object' > %t.o2.chk
// RUN: cmp %t.o2.gen %t.o2.rep
// RUN: cmp %t.o2.gen %t.o2.chk
// RUN: cmp %t.o0.gen %t.o2.gen
// RUN: %inputgen-gpu-build untouched -O0 %s %t.none
// RUN: %inputgen-gpu generate --seed=0 %t.none.generate --num-teams=2 --num-threads=64 --inputgen-data=%t.none.record | grep '^object' > %t.none.gen
// RUN: grep 'object args+0 ' %t.o0.gen > %t.out.written
// RUN: grep 'object args+0 ' %t.none.gen > %t.out.untouched
// RUN: not cmp -s %t.out.written %t.out.untouched
// RUN: grep 'object args+8 ' %t.o0.gen > %t.in.written
// RUN: grep 'object args+8 ' %t.none.gen > %t.in.untouched
// RUN: cmp %t.in.written %t.in.untouched
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// The arguments hold only the two pointers, whose bytes are left out.
// CHECK: {{^}}object args = 0xcbf29ce484222325{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NOT: object

#include "apps/gpu-thread-id.h"

void fill(int *Out, const int *In) {
  long I = GPU_TEAM_ID() * 64 + GPU_THREAD_ID();
  Out[I] = 2 * In[I] + (int)I;
}

void untouched(int *Out, const int *In) {
  long I = GPU_TEAM_ID() * 64 + GPU_THREAD_ID();
  (void)Out;
  (void)In[I];
}
