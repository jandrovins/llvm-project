// A by-value struct larger than the objects (2048 bytes, objects of 1024 by
// default): generation runs again with objects that hold the whole struct, so
// its member at 1024 is not the first bytes of the object its pointer member
// reaches, which come next in the pool. Each thread still writes its own copy
// and every thread reads the same inputs, in all three modes of one record, at
// -O0 and -O2.
// RUN: %inputgen-gpu-build big -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --num-threads=64 --inputgen-data=%t.o0.record | grep -v '^serialized' > %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.chk
// RUN: cmp %t.o0.gen %t.o0.rep
// RUN: cmp %t.o0.gen %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: %inputgen-gpu-build big -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --num-threads=64 --inputgen-data=%t.o2.record | grep -v '^serialized' > %t.o2.gen
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | sed -e 's/^replay //' > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | sed -e 's/^replay //' > %t.o2.chk
// RUN: cmp %t.o2.gen %t.o2.rep
// RUN: cmp %t.o2.gen %t.o2.chk
// RUN: cmp %t.o0.gen %t.o2.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// Every thread returns the same value: 10000 for reading its own write, 1000
// when X and the pointee's first int differ, which seed 0 draws apart (the
// pointee being X's bytes would make them equal), then 32 X + the pointee.
// CHECK: {{^}}result[0] = [[R:11[0-9][0-9][0-9]]]{{$}}
// CHECK-NEXT: {{^}}result[1] = [[R]]{{$}}
// CHECK-NEXT: {{^}}result[2] = [[R]]{{$}}
// CHECK-NEXT: {{^}}result[3] = [[R]]{{$}}
// CHECK: {{^}}result[63] = [[R]]{{$}}

#include "apps/gpu-thread-id.h"

struct Big {
  int *P;
  char Pad[1016];
  int X;
  char Rest[1020];
};

int big(struct Big F) {
  int T = (int)GPU_THREAD_ID();
  int X = F.X;
  int Pointee = F.P[0];
  F.X = T;
  return 10000 * (F.X == T) + 1000 * (X != Pointee) + 32 * X + Pointee;
}
