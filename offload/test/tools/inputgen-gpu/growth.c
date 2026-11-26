// Objects grow in the launch, by pieces that never move, so every pointer the
// program holds still reaches its object: an interior pointer of object A,
// held locally, in A itself and in object B, is written through after an
// access past A's 1024 bytes grows A, and every alias sees the writes, in all
// three modes, with no second run and one launch of __ig_entry. In a pool of
// 8192 bytes A's new piece fits after object 0's reservation, A, B and B's
// child. In 4096 bytes it does not: error 8, at the largest pool, where a run
// whose objects each hold the 1232 bytes needed leaves no room for the four
// objects, so generation does not run again.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build aliases -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --inputgen-data=%t.o0.record --time-kernels 2>&1 | FileCheck %s --check-prefixes=ONCE,GEN --implicit-check-not='generating again'
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate %t.o0.generate --pool-bytes=8192 --max-pool-bytes=8192 --inputgen-data=%t.o0.capped 2>&1 | FileCheck %s --check-prefixes=GEN --implicit-check-not='generating again'
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.capped | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o0.generate --pool-bytes=4096 --max-pool-bytes=4096 --inputgen-data=%t.o0.none 2>&1 | FileCheck %s --check-prefix=POOL
// RUN: not test -e %t.o0.none
// RUN: %inputgen-gpu-build aliases -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --inputgen-data=%t.o2.record --time-kernels 2>&1 | FileCheck %s --check-prefixes=ONCE,GEN --implicit-check-not='generating again'
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o2.generate --pool-bytes=4096 --max-pool-bytes=4096 --inputgen-data=%t.o2.none 2>&1 | FileCheck %s --check-prefix=POOL
// ONCE-COUNT-1: llvm-inputgen-gpu: kernel '__ig_entry' of 'aliases' took
// ONCE-NOT: kernel '__ig_entry'
// GEN: {{^}}result[0] = 233148{{$}}
// REP: {{^}}replay result[0] = 233148{{$}}
// POOL-NOT: generating again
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
  // Past A's 1024 bytes: A grows in the launch.
  volatile int *Far = &A->Values[300];
  *Far = 7;
  *A->Link = 23;
  int First = *B->Link;
  *B->Link = 31;
  return 10000 * First + 100 * *Local + *Child + *Far;
}
