// CUDA __constant__ memory with no value in the source is input too: the host
// generates it and writes it by name before every launch, since a kernel
// cannot write the constant bank. A __constant__ table with values, and a
// static one, which clang does not mark as host-set, keep theirs.
// RUN: %inputgen-gpu-build constants '-O0 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build constants '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

__constant__ float Coeffs[3];
__constant__ int Fixed[2] = {1, 2};
static __constant__ int Hidden[2] = {5, 6};

extern "C" __device__ int constants(int *p) {
  int I = p[0] & 1;
  printf("Coeffs=%g,%g,%g Fixed=%d Hidden=%d\n", Coeffs[0], Coeffs[1],
         Coeffs[2], Fixed[I], Hidden[I]);
  return int(Coeffs[0] * 16) * 100 + Fixed[I] * 10 + Hidden[I];
}

// Coeffs are generated multiples of 1/16; Fixed and Hidden keep theirs:
// -4.6875 * 16 * 100 + 1 * 10 + 5.
// GEN: {{^}}Coeffs=-4.6875,-12.5,-11.75 Fixed=1 Hidden=5{{$}}
// GEN: {{^}}result[0] = -7485{{$}}
// REP: {{^}}Coeffs=-4.6875,-12.5,-11.75 Fixed=1 Hidden=5{{$}}
// REP: {{^}}replay result[0] = -7485{{$}}
