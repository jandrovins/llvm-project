// A by-value argument gives each invocation a writable copy. Lane zero
// changes its copy after both lanes have read the input. Lane one must
// still see the original field after the second barrier.
// RUN: %inputgen-gpu-build edit_copy -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --num-threads=2 --int-min=7 --int-max=7 --inputgen-data=%t.o0.record | FileCheck %s
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s
// RUN: %inputgen-gpu-build edit_copy -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --num-threads=2 --int-min=7 --int-max=7 --inputgen-data=%t.o2.record | FileCheck %s
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// CHECK: result[0] = 789{{$}}
// CHECK: result[1] = 777{{$}}

#include "../apps/gpu-thread-id.h"

struct Params {
  volatile int Count;
  const int *Data;
};

int edit_copy(struct Params P) {
  int Initial = P.Count;
  GPU_TEAM_BARRIER();
  if (GPU_THREAD_ID() == 0)
    P.Count = 19;
  GPU_TEAM_BARRIER();
  return 100 * Initial + 10 * P.Data[0] + P.Count;
}
