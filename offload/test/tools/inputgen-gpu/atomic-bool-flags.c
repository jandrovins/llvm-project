// 128 threads load a bool atomically while thread 0 stores 1 to it, a byte no
// one read first. An atomic load is drawn in its bool range, not checked (the
// runtime cannot read bytes another thread may be storing), and loses its
// !range, so every thread reads 0 or 1, even with an integer range that holds
// neither, in all three modes of one record.
// RUN: %inputgen-gpu-build flags -O2 %s %t
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=9 %t.generate --num-threads=128 --inputgen-data=%t.record | FileCheck %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record | FileCheck %s
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK-COUNT-128: {{^(replay )?}}result[{{[0-9]+}}] = {{[01]}}{{$}}

#include "apps/gpu-thread-id.h"

int flags(_Bool *F) {
  if (GPU_THREAD_ID() == 0)
    __atomic_store_n(F, 1, __ATOMIC_RELAXED);
  return __atomic_load_n(F, __ATOMIC_RELAXED);
}
