// The default pool, and memory that follows the bytes a launch uses. Run alone
// (lit.local.cfg: --param inputgen-gpu-serial=1, -j1), as the default factory
// takes up to half the device's memory.
//  - With no pool option the factory takes at most half the device's memory
//    and at most 6 GiB, and the largest pool is the first: an elementwise
//    kernel of 4096 threads grows its arrays in one launch.
//  - An explicit largest pool above the default leaves the first pool the
//    default; one below it makes the first pool that largest (review F2).
//  - The same launch in a pool of 16 MiB and of 1 GiB copies the same bytes
//    to the device and back: the fixed part, object zero's reservation and the
//    pool's used part, never the rest of the pool.
//  - A pool smaller than the default largest that runs out is final, timed or
//    not, and allocates nothing more.
// REQUIRES: inputgen-gpu-serial, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// RUN: %inputgen-gpu-build add -O2 %s %t
// RUN: %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --inputgen-data=%t.default --report-memory 2> %t.default.err | FileCheck %s --check-prefix=LAST
// RUN: FileCheck %s --check-prefix=DEFAULT --implicit-check-not='generating again' < %t.default.err
// RUN: awk '/factory of/ { if ($4 > 6442450944 || $8 < 16777216) exit 1 }' %t.default.err
// RUN: %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --max-pool-bytes=68719476736 --inputgen-data=%t.above --report-memory 2> %t.above.err > /dev/null
// RUN: grep 'factory of' %t.default.err | sed -e 's/.*pool of \([0-9]*\) bytes.*/\1/' > %t.default.pool
// RUN: grep 'factory of' %t.above.err | sed -e 's/.*pool of \([0-9]*\) bytes.*/\1/' > %t.above.pool
// RUN: cmp %t.default.pool %t.above.pool
// RUN: %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --max-pool-bytes=16777216 --inputgen-data=%t.below --report-memory 2> %t.below.err > /dev/null
// RUN: FileCheck %s --check-prefix=SMALL < %t.below.err
// RUN: %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --pool-bytes=16777216 --max-pool-bytes=16777216 --inputgen-data=%t.small --report-memory 2> %t.small.err > /dev/null
// RUN: %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --pool-bytes=1073741824 --max-pool-bytes=1073741824 --inputgen-data=%t.large --report-memory 2> %t.large.err > /dev/null
// RUN: sed -e 's/.*; copied //' %t.small.err > %t.small.copied
// RUN: sed -e 's/.*; copied //' %t.large.err > %t.large.copied
// RUN: cmp %t.small.copied %t.large.copied
// RUN: cmp %t.small %t.large
// RUN: FileCheck %s --check-prefix=SMALL < %t.small.err
// RUN: FileCheck %s --check-prefix=LARGE < %t.large.err
// RUN: %not %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --pool-bytes=4096 --inputgen-data=%t.none 2>&1 | FileCheck %s --check-prefix=FINAL
// RUN: %not %inputgen-gpu-tool generate --seed=0 %t.generate --num-teams=16 --num-threads=256 --pool-bytes=4096 --inputgen-data=%t.none --time-kernels 2>&1 | FileCheck %s --check-prefixes=TIMED,FINAL
//
// LAST: {{^}}result[4095] = {{[0-9]+}}{{$}}
// DEFAULT: llvm-inputgen-gpu: factory of {{[0-9]+}} bytes, pool of {{[0-9]+}} bytes; copied {{[0-9]+}} bytes to the device and {{[0-9]+}} bytes from it
// SMALL: llvm-inputgen-gpu: factory of {{[0-9]+}} bytes, pool of 16777216 bytes; copied
// LARGE: llvm-inputgen-gpu: factory of {{[0-9]+}} bytes, pool of 1073741824 bytes; copied
// TIMED: llvm-inputgen-gpu: kernel '__ig_entry' of 'add' took {{[0-9]+[.][0-9][0-9][0-9]}} ms (out of memory: the pool ran out)
// FINAL-NOT: generating again
// FINAL: device GPU thread {{[0-9]+}} reported InputGen factory error 8: the objects need more than the pool, 4096 bytes; raise --pool-bytes

#include "apps/gpu-thread-id.h"

int add(int *A, int *B, int *C) {
  long I = GPU_TEAM_ID() * 256 + GPU_THREAD_ID();
  C[I] = A[I] + B[I];
  return C[I];
}
