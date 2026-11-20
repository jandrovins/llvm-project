// An object that grows moves, and every pointer the program holds to it still
// reaches it: an interior pointer of object A, held locally, in A itself and
// in object B, is written through after A grew past its capacity, and every
// alias sees the writes, in all three modes. Object 0 takes 1024 bytes, A, B
// and B's child 1024 each, and A grows to 2048 on a new block: 6144 bytes in
// all. With exactly that pool, and no larger one to retry with, generation
// succeeds; with 16 bytes less it is error 8, though growing A where it was
// would need only 5120 bytes: so A moved.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build aliases -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --pool-bytes=6144 --max-pool-bytes=6144 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o0.generate --pool-bytes=6128 --max-pool-bytes=6128 --inputgen-data=%t.o0.none 2>&1 | FileCheck %s --check-prefix=MOVED
// RUN: %inputgen-gpu-build aliases -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --pool-bytes=6144 --max-pool-bytes=6144 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o2.generate --pool-bytes=6128 --max-pool-bytes=6128 --inputgen-data=%t.o2.none 2>&1 | FileCheck %s --check-prefix=MOVED
// GEN: {{^}}result[0] = 233148{{$}}
// REP: {{^}}replay result[0] = 233148{{$}}
// MOVED: device GPU thread 0 reported InputGen factory error 8

struct Node {
  volatile int *volatile Link;
  volatile int *volatile Child;
  volatile int Values[64];
};

int aliases(struct Node *A, struct Node *B) {
  volatile int *Local = &A->Values[63];
  A->Link = Local;
  B->Link = Local;
  volatile int *Child = B->Child;
  *Child = 41;
  // Past A's 1024 bytes: A grows to 2048 and moves.
  volatile int *Far = &A->Values[300];
  *Far = 7;
  *A->Link = 23;
  int First = *B->Link;
  *B->Link = 31;
  return 10000 * First + 100 * *Local + *Child + *Far;
}
