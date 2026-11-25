// Generation runs again, saying so on standard error, while the launch's first
// error is one more memory fixes, and keeps the first run that fits. The next
// run takes the largest pool (--max-pool-bytes, 500 MiB by default) and objects
// of a share of it for twice the objects seen, at least 16 shares, but no
// smaller than any object needed: after an access needed larger objects
// (error 9) they grow, after the pool had no room for an object (error 8) at
// the largest pool they shrink, and after error 8 with a smaller pool only the
// pool grows. An elementwise kernel whose thread I reads element I of three
// shared arrays needs 4 * N bytes per array for N threads: 256 threads fit the
// default 1024-byte objects; 1024 and 4096 threads run again exactly once,
// with objects of 32768000 bytes, and the record of the run that is kept
// replays. With a largest pool of 8192 bytes the 4064 bytes needed leave room
// for two objects, fewer than the kernel needs: no run gets further, and
// whichever error comes first (9, or 8 once the objects are as large as
// needed) names --max-pool-bytes. A kernel reading four pointer targets needs
// six objects: with a pool of two it runs again once, with the largest pool;
// with a largest pool of 2048 bytes its objects shrink to 128 bytes. Each run
// loads the image again, so a global the program counts in starts at 0 in the
// run that is kept. A launch out of object ids (error 2) is not retried.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// RUN: %inputgen-gpu-build add -O2 %s %t.add
// RUN: %inputgen-gpu-build counted -O2 %s %t.counted
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-threads=256 --inputgen-data=%t.256 > %t.256.out 2> %t.256.err
// RUN: FileCheck %s --check-prefix=LAST256 < %t.256.out
// RUN: not grep 'generating again' %t.256.err
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=4 --num-threads=256 --inputgen-data=%t.1024 > %t.1024.out 2> %t.1024.err
// RUN: FileCheck %s --check-prefix=OBJECTS --implicit-check-not='generating again' < %t.1024.err
// RUN: FileCheck %s --check-prefix=LAST1024 < %t.1024.out
// RUN: grep '^result' %t.1024.out | sed -e 's/^/replay /' > %t.1024.results
// RUN: %inputgen-gpu replay %t.add.replay --inputgen-data=%t.1024 | grep '^replay result' > %t.1024.replay
// RUN: cmp %t.1024.results %t.1024.replay
// RUN: %inputgen-gpu replay-checked %t.add.generate --inputgen-data=%t.1024 | grep '^replay result' > %t.1024.checked
// RUN: cmp %t.1024.results %t.1024.checked
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=16 --num-threads=256 --inputgen-data=%t.4096 > %t.4096.out 2> %t.4096.err
// RUN: FileCheck %s --check-prefix=OBJECTS --implicit-check-not='generating again' < %t.4096.err
// RUN: FileCheck %s --check-prefix=LAST4096 < %t.4096.out
// RUN: %inputgen-gpu replay %t.add.replay --inputgen-data=%t.4096 | FileCheck %s --check-prefix=REPLAY4096
//
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=2048 --inputgen-data=%t.counted > %t.counted.out 2> %t.counted.err
// RUN: FileCheck %s --check-prefix=RETRY-COUNTED < %t.counted.err
// RUN: FileCheck %s --check-prefix=COUNTED < %t.counted.out
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=8192 --inputgen-data=%t.counted.once | FileCheck %s --check-prefix=COUNTED
// RUN: cmp %t.counted %t.counted.once
//
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=2048 --max-pool-bytes=2048 --inputgen-data=%t.shrunk > %t.shrunk.out 2> %t.shrunk.err
// RUN: FileCheck %s --check-prefix=SHRINK-COUNTED < %t.shrunk.err
// RUN: FileCheck %s --check-prefix=COUNTED < %t.shrunk.out
//
// RUN: rm -f %t.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=4 --num-threads=256 --max-pool-bytes=8192 --inputgen-data=%t.none 2>&1 | FileCheck %s --check-prefix=LARGEST
// RUN: not test -e %t.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.add.generate --max-objects=1 --inputgen-data=%t.ids > %t.ids.out 2>&1
// RUN: FileCheck %s --check-prefix=IDS < %t.ids.out
//
// Thread I's result is A[I] + B[I], two values from 0 to 16.
// LAST256: {{^}}result[255] = {{[0-9]+}}{{$}}
// OBJECTS: an access needs objects of {{[0-9]+}} bytes; generating again with objects of 32768000 bytes in a pool of 524288000 bytes
// LAST1024: {{^}}result[1023] = {{[0-9]+}}{{$}}
// LAST4096: {{^}}result[4095] = {{[0-9]+}}{{$}}
// REPLAY4096: {{^}}replay result[4095] = {{[0-9]+}}{{$}}
// RETRY-COUNTED: the pool of 2048 bytes ran out; generating again with objects of 1024 bytes in a pool of 524288000 bytes
// RETRY-COUNTED-NOT: generating again
// SHRINK-COUNTED: the pool of 2048 bytes ran out; generating again with objects of 128 bytes in a pool of 2048 bytes
// SHRINK-COUNTED-NOT: generating again
// The counter starts at 0 in the run that is kept, the first in its launch.
// COUNTED: {{^}}result[0] = {{[0-9]+}}{{$}}
// COUNTED-NOT: {{^}}result[0] = 1{{[0-9][0-9]$}}
// LARGEST: device GPU thread {{[0-9]+}} reported InputGen factory error {{[89]}}: the objects need more than the largest pool, 8192 bytes; raise --max-pool-bytes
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
