// An error while an object grows ends the launch like any other, even while
// the threads of its team wait for it at a barrier or spin on a flag it never
// sets: growth runs inside the lane turn of the launch-wide lock and waits for
// nothing, so its error 8 is the launch's and every thread stops at its next
// check. Thread 0 waits until the others are waiting, then writes P[1800],
// whose piece the 8192-byte pool, the largest, cannot hold after the
// arguments, P's first pieces and Flag's; the rest of warps 0 and 1 spin on an
// atomic load of a flag that starts at 0, and warps 2 and 3 wait at a team
// barrier. No run whose objects each hold the 7216 bytes P needs gets further,
// so the driver reports thread 0's error 8, within the time limit, at -O0 and
// -O2, without running again. NVIDIA only, as error-stops-launch-nvptx64.c.
// RUN: %inputgen-gpu-build stop -O0 %s %t.o0
// RUN: %not timeout 120 %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 %t.o0.generate --num-threads=128 --pool-bytes=8192 --max-pool-bytes=8192 --inputgen-data=%t.o0.record 2>&1 | FileCheck %s
// RUN: %inputgen-gpu-build stop -O2 %s %t.o2
// RUN: %not timeout 120 %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 %t.o2.generate --num-threads=128 --pool-bytes=8192 --max-pool-bytes=8192 --inputgen-data=%t.o2.record 2>&1 | FileCheck %s
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// CHECK-NOT: generating again
// CHECK: device GPU thread 0 reported InputGen factory error 8: the objects need more than the largest pool, 8192 bytes

#include "apps/gpu-thread-id.h"

int stop(int *P, int *Flag) {
  long T = GPU_THREAD_ID();
  if (T == 0) {
    unsigned long long Start = __builtin_readcyclecounter();
    while (__builtin_readcyclecounter() - Start < 2000000)
      ;
    P[1800] = 1;
    return 0;
  }
  if (T < 64) {
    while (!__atomic_load_n(Flag, __ATOMIC_ACQUIRE))
      ;
    return 1;
  }
  GPU_TEAM_BARRIER();
  return 2;
}
