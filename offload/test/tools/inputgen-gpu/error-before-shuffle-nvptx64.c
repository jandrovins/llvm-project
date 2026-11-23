// Lane 0 of each warp fails before a full-mask shuffle the other lanes take
// part in, reading from lane 0: the launch still ends, with lane 0's error,
// within the time limit. The shuffle's value from a lane that returned is
// undefined, and the launch's results are discarded anyway.
// RUN: %inputgen-gpu-build shuffle -O2 %s %t
// RUN: %not timeout 120 %inputgen-gpu generate --seed=0 %t.generate --num-threads=64 --inputgen-data=%t.record 2>&1 | FileCheck %s
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
//
// CHECK: device GPU thread {{0|32}} reported InputGen factory error 3

#include "apps/gpu-thread-id.h"

int shuffle(int *P) {
  int Lane = GPU_LANE_ID();
  int V = Lane ? P[Lane] : P[-1];
  return __nvvm_shfl_sync_idx_i32(0xffffffffu, V, 0, 31);
}
