// An error in one thread ends the launch, even while the threads of its team
// wait for it at a barrier or spin on a flag it never sets: the first error is
// the launch's, every thread stops at its next check, and threads that return
// leave the barrier to the others. Thread 0 waits until the others are
// waiting, then reads before its object (error 3); the rest of warps 0 and 1
// spin on an atomic load of a flag that starts at 0, and warps 2 and 3 wait at
// a team barrier. The driver reports thread 0's error within the time limit,
// at -O0 and -O2. NVIDIA only: thread 0 shares a warp with threads that spin,
// which only independent thread scheduling lets it leave; on a lockstep
// wavefront the program itself could spin forever before thread 0's branch.
// RUN: %inputgen-gpu-build stop -O0 %s %t.o0
// RUN: %not timeout 120 %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 %t.o0.generate --num-threads=128 --inputgen-data=%t.o0.record 2>&1 | FileCheck %s
// RUN: %inputgen-gpu-build stop -O2 %s %t.o2
// RUN: %not timeout 120 %inputgen-gpu generate --seed=0 --int-min=0 --int-max=0 %t.o2.generate --num-threads=128 --inputgen-data=%t.o2.record 2>&1 | FileCheck %s
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// CHECK: device GPU thread 0 reported InputGen factory error 3

#include "apps/gpu-thread-id.h"

int stop(int *P, int *Flag) {
  long T = GPU_THREAD_ID();
  if (T == 0) {
    unsigned long long Start = __builtin_readcyclecounter();
    while (__builtin_readcyclecounter() - Start < 2000000)
      ;
    return P[-1];
  }
  if (T < 64) {
    while (!__atomic_load_n(Flag, __ATOMIC_ACQUIRE))
      ;
    return 1;
  }
  GPU_TEAM_BARRIER();
  return 2;
}
