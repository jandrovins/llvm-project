// When the pool runs out (error 8) in every thread that fails, generation runs
// again with a pool twice as large, up to --max-pool-bytes, saying so on
// standard error, and keeps the first run that fits. An elementwise kernel
// whose thread I reads element I of three arrays needs about 4 * I bytes per
// array: 256 threads fit the default pool of the thread count times six
// 1024-byte objects, 1024 threads need one retry and 4096 threads three. The
// record of a retried run is the record of one run started with the final
// pool. Each run loads the image again, so a global the program counts in
// starts at 0 in the run that is kept. A run at the largest pool that still
// runs out is error 8, naming --max-pool-bytes; a thread out of object ids
// (error 2) is not retried.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// RUN: %inputgen-gpu-build add -O2 %s %t.add
// RUN: %inputgen-gpu-build counted -O2 %s %t.counted
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-threads=256 --inputgen-data=%t.256 > %t.256.out 2> %t.256.err
// RUN: FileCheck %s --check-prefix=LAST256 < %t.256.out
// RUN: not grep 'ran out' %t.256.err
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=4 --num-threads=256 --inputgen-data=%t.1024 > %t.1024.out 2> %t.1024.err
// RUN: FileCheck %s --check-prefix=RETRY1024 < %t.1024.err
// RUN: FileCheck %s --check-prefix=LAST1024 < %t.1024.out
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=4 --num-threads=256 --pool-bytes=12582912 --inputgen-data=%t.1024.once > %t.1024.once.out 2> %t.1024.once.err
// RUN: not grep 'ran out' %t.1024.once.err
// RUN: cmp %t.1024 %t.1024.once
// RUN: grep '^result' %t.1024.out > %t.1024.results
// RUN: grep '^result' %t.1024.once.out > %t.1024.once.results
// RUN: cmp %t.1024.results %t.1024.once.results
// RUN: %inputgen-gpu replay %t.add.replay --inputgen-data=%t.1024 | FileCheck %s --check-prefix=REPLAY1024
// RUN: %inputgen-gpu replay-checked %t.add.generate --inputgen-data=%t.1024 | FileCheck %s --check-prefix=REPLAY1024
//
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=16 --num-threads=256 --inputgen-data=%t.4096 > %t.4096.out 2> %t.4096.err
// RUN: FileCheck %s --check-prefix=RETRY4096 < %t.4096.err
// RUN: FileCheck %s --check-prefix=LAST4096 < %t.4096.out
// RUN: %inputgen-gpu generate --seed=0 %t.add.generate --num-teams=16 --num-threads=256 --pool-bytes=201326592 --inputgen-data=%t.4096.once > %t.4096.once.out
// RUN: cmp %t.4096 %t.4096.once
// RUN: grep '^result' %t.4096.out > %t.4096.results
// RUN: grep '^result' %t.4096.once.out > %t.4096.once.results
// RUN: cmp %t.4096.results %t.4096.once.results
//
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=2048 --inputgen-data=%t.counted > %t.counted.out 2> %t.counted.err
// RUN: FileCheck %s --check-prefix=RETRY-COUNTED < %t.counted.err
// RUN: FileCheck %s --check-prefix=COUNTED < %t.counted.out
// RUN: %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=4096 --inputgen-data=%t.counted.once | FileCheck %s --check-prefix=COUNTED
// RUN: cmp %t.counted %t.counted.once
//
// RUN: %not %inputgen-gpu generate --seed=0 %t.counted.generate --pool-bytes=2048 --max-pool-bytes=2048 --inputgen-data=%t.none 2>&1 | FileCheck %s --check-prefix=LARGEST
// RUN: not test -e %t.none
// RUN: %not %inputgen-gpu generate --seed=0 %t.add.generate --objects-per-thread=1 --inputgen-data=%t.ids > %t.ids.out 2>&1
// RUN: FileCheck %s --check-prefix=IDS < %t.ids.out
//
// Thread I's result is A[I] + B[I], two values from 0 to 16.
// LAST256: {{^}}result[255] = {{[0-9]+}}{{$}}
// RETRY1024: the pool of 6291456 bytes ran out; generating again with 12582912
// RETRY1024-NOT: ran out
// LAST1024: {{^}}result[1023] = {{[0-9]+}}{{$}}
// REPLAY1024: {{^}}replay result[1023] = {{[0-9]+}}{{$}}
// RETRY4096: the pool of 25165824 bytes ran out; generating again with 50331648
// RETRY4096-NEXT: the pool of 50331648 bytes ran out; generating again with 100663296
// RETRY4096-NEXT: the pool of 100663296 bytes ran out; generating again with 201326592
// RETRY4096-NOT: ran out
// LAST4096: {{^}}result[4095] = {{[0-9]+}}{{$}}
// RETRY-COUNTED: the pool of 2048 bytes ran out; generating again with 4096
// RETRY-COUNTED-NOT: ran out
// The counter starts at 0 in the run that is kept, the first in its launch.
// COUNTED: {{^}}result[0] = {{[0-9]+}}{{$}}
// COUNTED-NOT: {{^}}result[0] = 1{{[0-9][0-9]$}}
// LARGEST: device GPU thread 0 reported InputGen factory error 8: the objects need more than the largest pool, 2048 bytes; raise --max-pool-bytes
// IDS: device GPU thread 0 reported InputGen factory error 2
// IDS-NOT: ran out

#include "apps/gpu-thread-id.h"

int add(int *A, int *B, int *C) {
  // Teams of 256 threads.
  long I = GPU_TEAM_ID() * 256 + GPU_THREAD_ID();
  C[I] = A[I] + B[I];
  return C[I];
}

// The program's own global, which it writes, so never input.
int Counter;

// Counts its launches in a global, then reads past its 1024-byte object.
int counted(int *P) {
  int Old = __atomic_fetch_add(&Counter, 1, __ATOMIC_RELAXED);
  return Old * 100 + P[300];
}
