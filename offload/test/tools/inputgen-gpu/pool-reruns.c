// The two reruns error 8 keeps at the largest pool (review F5), each once,
// then a record that replays to the same results:
//  - `grown`: three objects are created, then each grows past its first 1024
//    bytes; in 5120 bytes the third cannot grow (the second's piece is
//    clipped to what the pool has left), so the next run gives every object a
//    first piece of the 1280 bytes they needed;
//  - `created`: A grows, then two more objects are created from Rest; in 5216
//    bytes the last does not fit, so the next run gives every object a first
//    piece of the 1040 bytes A needed, which five objects fit.
// A run that runs again copies back only the factory's fixed part, which
// holds the launch's error and its sizing, not the pool's used part (review
// F3): the first run copies fewer bytes back than the second.
// RUN: %inputgen-gpu-build grown -O2 %s %t.grown
// RUN: %inputgen-gpu-build created -O2 %s %t.created
// RUN: %inputgen-gpu generate --seed=0 %t.grown.generate --pool-bytes=5120 --max-pool-bytes=5120 --inputgen-data=%t.grown.record --time-kernels --report-memory > %t.grown.gen 2> %t.grown.err
// RUN: FileCheck %s --check-prefix=GROWN --match-full-lines < %t.grown.err
// RUN: awk '/factory of/ { From[++N] = $(NF - 3) } END { exit !(N == 2 && From[1] < From[2]) }' %t.grown.err
// RUN: %inputgen-gpu replay %t.grown.replay --inputgen-data=%t.grown.record | grep '^replay result' | sed -e 's/^replay //' > %t.grown.rep
// RUN: grep '^result' %t.grown.gen | cmp - %t.grown.rep
// RUN: %inputgen-gpu generate --seed=0 %t.created.generate --pool-bytes=5216 --max-pool-bytes=5216 --inputgen-data=%t.created.record --time-kernels > %t.created.gen 2> %t.created.err
// RUN: FileCheck %s --check-prefix=CREATED --match-full-lines < %t.created.err
// RUN: %inputgen-gpu replay-checked %t.created.generate --inputgen-data=%t.created.record | grep '^replay result' | sed -e 's/^replay //' > %t.created.chk
// RUN: grep '^result' %t.created.gen | cmp - %t.created.chk
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GROWN: llvm-inputgen-gpu: factory of {{[0-9]+}} bytes, pool of 5120 bytes; copied {{[0-9]+}} bytes to the device and {{[0-9]+}} bytes from it
// GROWN-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'grown' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: the pool ran out; relaunching)
// GROWN-NEXT: llvm-inputgen-gpu: the pool of 5120 bytes ran out; generating again with objects of 1280 bytes in a pool of 5120 bytes
// GROWN-NEXT: llvm-inputgen-gpu: factory of {{[0-9]+}} bytes, pool of 5120 bytes; copied {{[0-9]+}} bytes to the device and {{[0-9]+}} bytes from it
// GROWN-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'grown' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (relaunch 1: the pool ran out)
// CREATED: llvm-inputgen-gpu: kernel '__ig_entry' of 'created' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: the pool ran out; relaunching)
// CREATED-NEXT: llvm-inputgen-gpu: the pool of 5216 bytes ran out; generating again with objects of 1040 bytes in a pool of 5216 bytes
// CREATED-NEXT: llvm-inputgen-gpu: kernel '__ig_entry' of 'created' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (relaunch 1: the pool ran out)

int grown(volatile int *A, volatile int *B, volatile int *C) {
  volatile int *P = A, *Q = B, *R = C;
  return P[319] + Q[319] + R[319];
}

int created(volatile int *A, volatile int *volatile *Rest) {
  int X = A[257];
  volatile int *B = Rest[0];
  volatile int *C = Rest[1];
  return X + B[0] + C[0];
}
