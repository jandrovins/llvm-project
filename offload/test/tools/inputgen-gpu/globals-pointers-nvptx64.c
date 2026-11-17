// A generated input global holds no pointer, so reading one from it is error
// 5, directly and through a helper. A pointer to an input global held by a
// static constant reads the global's generated value.
// RUN: %inputgen-gpu-build pointer_load '-O0 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.load
// RUN: not %inputgen-gpu generate %t.load.generate --inputgen-data=%t.load.record 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: %inputgen-gpu-build pointer_load '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.load.o2
// RUN: not %inputgen-gpu generate %t.load.o2.generate --inputgen-data=%t.load.o2.record 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: %inputgen-gpu-build holder '-O0 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.holder
// RUN: %inputgen-gpu generate %t.holder.generate --inputgen-data=%t.holder.record | FileCheck %s --check-prefix=HOLDER
// RUN: %inputgen-gpu replay %t.holder.replay --inputgen-data=%t.holder.record | FileCheck %s --check-prefix=HOLDER-REP
// RUN: %inputgen-gpu replay-checked %t.holder.generate --inputgen-data=%t.holder.record | FileCheck %s --check-prefix=HOLDER-REP
// RUN: %inputgen-gpu-build holder '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.holder.o2
// RUN: %inputgen-gpu generate %t.holder.o2.generate --inputgen-data=%t.holder.o2.record | FileCheck %s --check-prefix=HOLDER
// RUN: %inputgen-gpu replay %t.holder.o2.replay --inputgen-data=%t.holder.o2.record | FileCheck %s --check-prefix=HOLDER-REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

__device__ int *Pointer;
__device__ int Value;
static __device__ int *const Holder = &Value;

__device__ __attribute__((noinline)) int deref(int **Slot) { return **Slot; }

extern "C" __device__ int pointer_load(int *p) {
  return deref(&Pointer) + p[0];
}

extern "C" __device__ int holder(void) { return *Holder; }

// TYPE: llvm-inputgen-gpu: error: device GPU thread 0 reported InputGen factory error 5
// Value is generated, 13, and read through the static holder.
// HOLDER: {{^}}result[0] = 13{{$}}
// HOLDER-REP: {{^}}replay result[0] = 13{{$}}
