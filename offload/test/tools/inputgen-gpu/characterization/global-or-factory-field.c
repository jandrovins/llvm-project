// A single pointer load may read either an input object's pointer field or
// an input global. Only the first has a generated target. Swap the choice
// while consuming the same record to check the global error in checked replay.
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build read_field '-O2 -x cuda --cuda-device-only -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/../Inputs/cuda-globals.h' %s %t.good
// RUN: %inputgen-gpu-build read_field '-O2 -x cuda --cuda-device-only -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/../Inputs/cuda-globals.h -DREVERSE' %s %t.bad
// RUN: %inputgen-gpu generate %t.good.generate --int-min=7 --int-max=7 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.good.replay --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.good.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu generate %t.bad.generate --int-min=7 --int-max=7 --inputgen-data=%t.unused 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: %not %inputgen-gpu replay-checked %t.bad.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=ERROR
// GEN: {{^}}result[0] = 7{{$}}
// REP: {{^}}replay result[0] = 7{{$}}
// ERROR: device GPU thread 0 reported InputGen factory error 5

__device__ int *Global;

extern "C" __device__ int read_field(int **Field, int Choose) {
  bool UseField = Choose & 1;
#ifdef REVERSE
  UseField = !UseField;
#endif
  int **Slot = UseField ? Field : &Global;
  return **Slot;
}
