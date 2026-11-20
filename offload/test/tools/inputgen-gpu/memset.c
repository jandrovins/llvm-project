// A memset of an object writes its bytes, so they are not input: reads after
// it see what it wrote, also a pointer field zeroed to null, in generate and
// replay, at -O0 and -O2. A memset past its object's end grows the object; one
// starting before it is error 3, reported before it runs.
// RUN: %inputgen-gpu-build zeroed -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build zeroed -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build overrun -O2 %s %t.overrun
// RUN: %inputgen-gpu generate --seed=0 %t.overrun.generate --object-bytes=1024 --inputgen-data=%t.overrun.record | FileCheck %s --check-prefix=GROWN
// RUN: %inputgen-gpu replay %t.overrun.replay --inputgen-data=%t.overrun.record | FileCheck %s --check-prefix=GROWN-REP
// RUN: %inputgen-gpu replay-checked %t.overrun.generate --inputgen-data=%t.overrun.record | FileCheck %s --check-prefix=GROWN-REP
// RUN: %inputgen-gpu-build before -O2 %s %t.before
// RUN: %not %inputgen-gpu generate --seed=0 %t.before.generate --inputgen-data=%t.unused 2>&1 | FileCheck %s --check-prefix=ACCESS
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 15{{$}}
// REP: {{^}}replay result[0] = 15{{$}}
// GROWN: {{^}}result[0] = 0{{$}}
// GROWN-REP: {{^}}replay result[0] = 0{{$}}
// ACCESS: device GPU thread 0 reported InputGen factory error 3

struct Point {
  double X, Y;
  int *Pointer;
  int Id;
};

long zeroed(struct Point *P, int *A) {
  // Read A[1] first: it stays input, and the memset then overwrites it.
  volatile int *VA = A;
  int Before = VA[1];
  __builtin_memset(P, 0, sizeof(*P));
  __builtin_memset(A, 0xff, 4 * sizeof(int));
  volatile struct Point *VP = P;
  long Seen = 0;
  Seen |= (long)(VP->X == 0 && VP->Y == 0 && VP->Id == 0) << 0;
  Seen |= (long)(VP->Pointer == 0) << 1;
  Seen |= (long)(VA[0] == -1 && VA[3] == -1) << 2;
  Seen |= (long)(VA[1] == -1 && Before >= 0) << 3;
  return Seen;
}

int overrun(int *A) {
  __builtin_memset(A, 0, 2048);
  return A[0];
}

int before(int *A) {
  __builtin_memset(A - 1, 0, 8);
  return A[0];
}
