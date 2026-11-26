// Both lanes first read both by-value arguments. Each lane then changes a
// different argument and reads back both fields after a barrier. Use
// differently sized structs and a scalar between them in the signature.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// RUN: %inputgen-gpu-build edit_two_copies -O0 %s %t
// RUN: %inputgen-gpu generate %t.generate --num-threads=2 --int-min=7 --int-max=7 --inputgen-data=%t.record | FileCheck %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record | FileCheck %s

// Before is 84 in both lanes. Afterward lane zero sees (13, 7) and lane one
// sees (7, 19).
// CHECK: result[0] = 841307{{$}}
// CHECK: result[1] = 840719{{$}}

#include "../apps/gpu-thread-id.h"

struct First {
  volatile int Value;
  int Unused[4];
};

struct Second {
  int Prefix;
  volatile int Value;
};

int edit_two_copies(struct First A, int Bias, struct Second B) {
  int Before = A.Value + 10 * B.Value + Bias;
  GPU_TEAM_BARRIER();
  if (GPU_THREAD_ID() == 0)
    A.Value = 13;
  else
    B.Value = 19;
  GPU_TEAM_BARRIER();
  return 10000 * Before + 100 * A.Value + B.Value;
}
