// A by-value struct's members are drawn by the program's own loads, whatever
// path reaches them, since the struct is no longer copied first (plan
// Amendment 1): bools of an array read through a variable index, bytes of a
// second array compared with 10 through the same index, and a bool read in a
// helper the struct's address is passed to. With an integer range of [5, 9]
// the bools still read 0 or 1 (a load that needs a bool and reads anything
// else is error 5), and every thread reads the same inputs, in all three modes
// of one record, at -O0 and -O2.
// RUN: %inputgen-gpu-build hints -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=9 %t.o0.generate --num-threads=64 --inputgen-data=%t.o0.record | grep -v '^serialized' > %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.chk
// RUN: cmp %t.o0.gen %t.o0.rep
// RUN: cmp %t.o0.gen %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: %inputgen-gpu-build hints -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=9 %t.o2.generate --num-threads=64 --inputgen-data=%t.o2.record | grep -v '^serialized' > %t.o2.gen
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | sed -e 's/^replay //' > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | sed -e 's/^replay //' > %t.o2.chk
// RUN: cmp %t.o2.gen %t.o2.rep
// RUN: cmp %t.o2.gen %t.o2.chk
// RUN: FileCheck %s < %t.o2.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// Thread T returns its lane K = T & 3 and the bits it read: the bool A[K],
// whether B[K] < 10, and the helper's bool; threads with the same K agree.
// CHECK: {{^}}result[0] = [[R0:[0-7]]]{{$}}
// CHECK-NEXT: {{^}}result[1] = [[R1:1[0-7]]]{{$}}
// CHECK-NEXT: {{^}}result[2] = [[R2:2[0-7]]]{{$}}
// CHECK-NEXT: {{^}}result[3] = [[R3:3[0-7]]]{{$}}
// CHECK-NEXT: {{^}}result[4] = [[R0]]{{$}}
// CHECK-NEXT: {{^}}result[5] = [[R1]]{{$}}
// CHECK-NEXT: {{^}}result[6] = [[R2]]{{$}}
// CHECK-NEXT: {{^}}result[7] = [[R3]]{{$}}

#include "apps/gpu-thread-id.h"

struct Flags {
  _Bool A[4];
  unsigned char B[4];
  _Bool Helper;
};

__attribute__((noinline)) static int helper(const struct Flags *F) {
  return F->Helper;
}

int hints(struct Flags F) {
  int K = (int)(GPU_THREAD_ID() & 3);
  return 10 * K + F.A[K] + 2 * (F.B[K] < 10) + 4 * helper(&F);
}
