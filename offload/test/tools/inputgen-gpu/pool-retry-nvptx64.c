// Objects grow in the launch, so generation runs again only when the largest
// pool runs out, saying so on standard error, and keeps the first run that
// fits. An elementwise kernel whose thread I reads element I of three shared
// arrays needs 4 * N bytes per array for N threads: 256, 1024 and 4096 threads
// grow the arrays from their first 1024 bytes in one launch, with no second
// run and one launch of __ig_entry, and the record replays. With a largest
// pool of 8192 bytes, the first pool, the arrays outgrow it, and a run whose
// objects each hold the 4096 bytes needed leaves room for two objects, fewer
// than the kernel needs: no run gets further, and the error names
// --max-pool-bytes. A kernel reading four pointer targets needs six objects:
// in a pool of two, smaller than the largest, the error is final and names
// --pool-bytes; in a pool of eight it fits; with a largest pool of two its
// objects shrink to 128 bytes in one more run. Both records are the same.
// Each run loads the image again, so a global the program counts in starts at
// 0 in the run that is kept. A launch out of object ids (error 2) is not
// retried.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// RUN: %inputgen-gpu-build add -O2 %s %t.add
// RUN: %inputgen-gpu-build counted -O2 %s %t.counted
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-threads=256 --inputgen-data=%t.256 --time-kernels > %t.256.out 2> %t.256.err
// RUN: FileCheck %s --check-prefix=LAST256 < %t.256.out
// RUN: FileCheck %s --check-prefix=ONCE --implicit-check-not='generating again' < %t.256.err
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=4 --num-threads=256 --inputgen-data=%t.1024 --time-kernels > %t.1024.out 2> %t.1024.err
// RUN: FileCheck %s --check-prefix=ONCE --implicit-check-not='generating again' < %t.1024.err
// RUN: FileCheck %s --check-prefix=LAST1024 < %t.1024.out
// RUN: grep '^result' %t.1024.out | sed -e 's/^/replay /' > %t.1024.results
// RUN: %inputgen-gpu replay %t.add.replay --inputgen-data=%t.1024 | grep '^replay result' > %t.1024.replay
// RUN: cmp %t.1024.results %t.1024.replay
// RUN: %inputgen-gpu replay-checked %t.add.generate --inputgen-data=%t.1024 | grep '^replay result' > %t.1024.checked
// RUN: cmp %t.1024.results %t.1024.checked
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=16 --num-threads=256 --inputgen-data=%t.4096 --time-kernels > %t.4096.out 2> %t.4096.err
// RUN: FileCheck %s --check-prefix=ONCE --implicit-check-not='generating again' < %t.4096.err
// RUN: FileCheck %s --check-prefix=LAST4096 < %t.4096.out
// RUN: %inputgen-gpu replay %t.add.replay --inputgen-data=%t.4096 | FileCheck %s --check-prefix=REPLAY4096
//
// RUN: rm -f %t.counted
// RUN: %not %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=2048 --inputgen-data=%t.counted 2>&1 | FileCheck %s --check-prefix=SMALL-COUNTED
// RUN: not test -e %t.counted
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=8192 --max-pool-bytes=8192 --inputgen-data=%t.counted.once | FileCheck %s --check-prefix=COUNTED
//
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=2048 --max-pool-bytes=2048 --inputgen-data=%t.shrunk > %t.shrunk.out 2> %t.shrunk.err
// RUN: FileCheck %s --check-prefix=SHRINK-COUNTED < %t.shrunk.err
// RUN: FileCheck %s --check-prefix=COUNTED < %t.shrunk.out
// RUN: cmp %t.counted.once %t.shrunk
//
// RUN: rm -f %t.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=4 --num-threads=256 --max-pool-bytes=8192 --inputgen-data=%t.none 2>&1 | FileCheck %s --check-prefix=LARGEST
// RUN: not test -e %t.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.add.generate --max-objects=1 --inputgen-data=%t.ids > %t.ids.out 2>&1
// RUN: FileCheck %s --check-prefix=IDS < %t.ids.out
//
// Thread I's result is A[I] + B[I], two values from 0 to 16.
// LAST256: {{^}}result[255] = {{[0-9]+}}{{$}}
// ONCE-COUNT-1: llvm-inputgen-gpu: kernel '__ig_entry' of 'add' took
// ONCE-NOT: kernel '__ig_entry'
// LAST1024: {{^}}result[1023] = {{[0-9]+}}{{$}}
// LAST4096: {{^}}result[4095] = {{[0-9]+}}{{$}}
// REPLAY4096: {{^}}replay result[4095] = {{[0-9]+}}{{$}}
// SMALL-COUNTED-NOT: generating again
// SMALL-COUNTED: device GPU thread {{[0-9]+}} reported InputGen factory error 8: the objects need more than the pool, 2048 bytes; raise --pool-bytes
// SHRINK-COUNTED: the pool of 2048 bytes ran out; generating again with objects of 128 bytes in a pool of 2048 bytes
// SHRINK-COUNTED-NOT: generating again
// The counter starts at 0 in the run that is kept, the first in its launch.
// COUNTED: {{^}}result[0] = {{[0-9]+}}{{$}}
// COUNTED-NOT: {{^}}result[0] = 1{{[0-9][0-9]$}}
// LARGEST-NOT: generating again
// LARGEST: device GPU thread {{[0-9]+}} reported InputGen factory error 8: the objects need more than the largest pool, 8192 bytes; raise --max-pool-bytes
// IDS: device GPU thread {{[0-9]+}} reported InputGen factory error 2
// IDS-NOT: generating again

#include "apps/gpu-thread-id.h"

int add(int *A, int *B, int *C) {
  // Teams of 256 threads.
  long I = GPU_TEAM_ID() * 256 + GPU_THREAD_ID();
  C[I] = A[I] + B[I];
  return C[I];
}

// The program's own global, which it writes, so never input.
int Counter;

// Counts its launches in a global, then reads four pointer targets: object 0,
// P's object and the four targets need six 1024-byte objects.
int counted(int **P) {
  int Old = __atomic_fetch_add(&Counter, 1, __ATOMIC_RELAXED);
  return Old * 100 + P[0][0] + P[1][0] + P[2][0] + P[3][0];
}
