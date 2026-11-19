// A __device__ variable the program writes is its own state, not input: a
// counter it increments, a value it stores and reads back, and a buffer it
// writes keep their initial values in every mode and are not recorded. A variable it only reads is input. One thread, so that the
// counter's old value is deterministic in each launch.
// RUN: %inputgen-gpu-build written '-O0 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build written '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: grep -c Read %t.o2.record
// RUN: not grep -c Counter %t.o2.record
// RUN: not grep -c Scratch %t.o2.record
// RUN: not grep -c Buffer %t.o2.record
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

__device__ int Counter;
__device__ int Scratch;
__device__ char Buffer[8];
__device__ int Read;

extern "C" __device__ int written(void) {
  int Old = __atomic_fetch_add(&Counter, 1, __ATOMIC_RELAXED);
  Scratch = 5;
  Buffer[7] = Buffer[0];
  return Buffer[0] * 10000 + Old * 1000 + Scratch * 100 + Read;
}

// Counter starts at 0 in every launch, Scratch reads its store, Buffer is
// zero, and Read is generated: 0 * 10000 + 0 * 1000 + 5 * 100 + 1.
// GEN: {{^}}result[0] = 501{{$}}
// REP: {{^}}replay result[0] = 501{{$}}
