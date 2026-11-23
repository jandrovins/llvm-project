// Objects never move. An access past an object's capacity makes generation run
// again with larger objects, and every pointer the program holds still reaches
// its object: an interior pointer of object A, held locally, in A itself and in
// object B, is written through after an access past A's 1024 bytes, and every
// alias sees the writes, in all three modes. The second run gives every object
// 2048 bytes: object 0's reservation, A, B and B's child take 8192 bytes. With
// the pool already at its largest, 8192 bytes, only the objects grow and the
// second run succeeds; with a largest pool of 4096 bytes the second run has no
// room for them, error 8.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build aliases -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --inputgen-data=%t.o0.record 2>&1 | FileCheck %s --check-prefixes=RETRY,GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate %t.o0.generate --pool-bytes=8192 --max-pool-bytes=8192 --inputgen-data=%t.o0.capped 2>&1 | FileCheck %s --check-prefixes=RETRY,GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.capped | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o0.generate --pool-bytes=4096 --max-pool-bytes=4096 --inputgen-data=%t.o0.none 2>&1 | FileCheck %s --check-prefixes=RETRY,POOL
// RUN: not test -e %t.o0.none
// RUN: %inputgen-gpu-build aliases -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --inputgen-data=%t.o2.record 2>&1 | FileCheck %s --check-prefixes=RETRY,GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o2.generate --pool-bytes=4096 --max-pool-bytes=4096 --inputgen-data=%t.o2.none 2>&1 | FileCheck %s --check-prefixes=RETRY,POOL
// RETRY: llvm-inputgen-gpu: an access needs objects of 1220 bytes; generating again with objects of 2048 bytes
// GEN: {{^}}result[0] = 233148{{$}}
// REP: {{^}}replay result[0] = 233148{{$}}
// POOL: device GPU thread 0 reported InputGen factory error 8: the objects need more than the largest pool, 4096 bytes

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
  // Past A's 1024 bytes: generation runs again with larger objects.
  volatile int *Far = &A->Values[300];
  *Far = 7;
  *A->Link = 23;
  int First = *B->Link;
  *B->Link = 31;
  return 10000 * First + 100 * *Local + *Child + *Far;
}
