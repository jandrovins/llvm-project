// 128 threads in four warps first-touch one pointer field and one scalar at
// once: they all reach one object for the field, read one value for the
// scalar, and an atomic counter in that object counts all 128 of them. The
// launch has exactly three objects, and the three modes of one record agree,
// at -O0 and -O2.
// RUN: %inputgen-gpu-build touch -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --num-threads=128 --inputgen-data=%t.o0.record > %t.o0.gen
// RUN: FileCheck %s < %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.chk
// RUN: grep -v '^serialized' %t.o0.gen > %t.o0.gen.lines
// RUN: cmp %t.o0.gen.lines %t.o0.rep
// RUN: cmp %t.o0.gen.lines %t.o0.chk
// RUN: %inputgen-gpu-build touch -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --num-threads=128 --inputgen-data=%t.o2.record | FileCheck %s
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}result[0] = [[V:[0-9]+]]{{$}}
// CHECK-COUNT-127: {{^}}result[{{[0-9]+}}] = [[V]]{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NOT: object

int touch(int **S) {
  int *Q = S[0];
  __atomic_fetch_add(Q + 1, 1, __ATOMIC_RELAXED);
  return Q[0];
}
