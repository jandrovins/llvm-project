// Objects never move. An access past an object's capacity makes generation run
// again with larger objects, and every pointer the program holds still reaches
// its object: an interior pointer of object A, held locally, in A itself and in
// object B, is written through after an access past A's 1024 bytes, and every
// alias sees the writes, in all three modes. The second run takes the largest
// pool, 500 MiB by default, shared out among 16 objects (twice the 4 seen, at
// least 16): 32768000 bytes each. With a largest pool of 8192 bytes a 16th of
// it is less than the 1220 bytes needed, so the objects take 1232 bytes, and
// the 4 objects (object 0's reservation, A, B and B's child) fit; with 4096
// bytes they do not, so generation does not run again: error 9.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build aliases -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --inputgen-data=%t.o0.record 2>&1 | FileCheck %s --check-prefixes=RETRY,GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate %t.o0.generate --pool-bytes=8192 --max-pool-bytes=8192 --inputgen-data=%t.o0.capped 2>&1 | FileCheck %s --check-prefixes=CAPPED,GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.capped | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o0.generate --pool-bytes=4096 --max-pool-bytes=4096 --inputgen-data=%t.o0.none 2>&1 | FileCheck %s --check-prefix=POOL
// RUN: not test -e %t.o0.none
// RUN: %inputgen-gpu-build aliases -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --inputgen-data=%t.o2.record 2>&1 | FileCheck %s --check-prefixes=RETRY,GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.o2.generate --pool-bytes=4096 --max-pool-bytes=4096 --inputgen-data=%t.o2.none 2>&1 | FileCheck %s --check-prefix=POOL
// RETRY: llvm-inputgen-gpu: an access needs objects of 1220 bytes; generating again with objects of 32768000 bytes in a pool of 524288000 bytes
// CAPPED: llvm-inputgen-gpu: an access needs objects of 1220 bytes; generating again with objects of 1232 bytes in a pool of 8192 bytes
// GEN: {{^}}result[0] = 233148{{$}}
// REP: {{^}}replay result[0] = 233148{{$}}
// POOL-NOT: generating again
// POOL: device GPU thread 0 reported InputGen factory error 9: the objects need more than the largest pool, 4096 bytes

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
