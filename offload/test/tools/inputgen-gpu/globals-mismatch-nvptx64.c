// A record replayed on an image whose input globals differ stops before the
// program runs, naming the global: one that is missing, has another size, got
// a value in the source, or that the program now writes. An image declaring
// the same globals in another order replays the record.
// RUN: %inputgen-gpu-build mismatch '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t
// RUN: %inputgen-gpu generate %t.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu-build mismatch '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h -DVARIANT=1' %s %t.initialized
// RUN: not %inputgen-gpu replay %t.initialized.replay --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NATIVE,NO-RESULT
// RUN: not %inputgen-gpu replay-checked %t.initialized.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NOT-INPUT,NO-RESULT
// RUN: %inputgen-gpu-build mismatch '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h -DVARIANT=2' %s %t.resized
// RUN: not %inputgen-gpu replay %t.resized.replay --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NATIVE,NO-RESULT
// RUN: not %inputgen-gpu replay-checked %t.resized.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=RESIZED,NO-RESULT
// RUN: %inputgen-gpu-build mismatch '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h -DVARIANT=3' %s %t.missing
// RUN: not %inputgen-gpu replay %t.missing.replay --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NATIVE,NO-RESULT
// RUN: not %inputgen-gpu replay-checked %t.missing.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NOT-INPUT,NO-RESULT
// RUN: %inputgen-gpu-build mismatch '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h -DVARIANT=4' %s %t.written
// RUN: not %inputgen-gpu replay %t.written.replay --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NATIVE,NO-RESULT
// RUN: not %inputgen-gpu replay-checked %t.written.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefixes=NOT-INPUT,NO-RESULT
// RUN: %inputgen-gpu-build mismatch '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h -DVARIANT=5' %s %t.reordered
// RUN: %inputgen-gpu replay %t.reordered.replay --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.reordered.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

#if !defined(VARIANT)
__device__ int Config;
__device__ int Other;
#elif VARIANT == 1
__device__ int Config = 3;
__device__ int Other;
#elif VARIANT == 2
__device__ long Config;
__device__ int Other;
#elif VARIANT == 3
#define Config 0
__device__ int Other;
#elif VARIANT == 4
__device__ int Config;
__device__ int Other;
#define WRITES_CONFIG
#elif VARIANT == 5
__device__ int Other;
__device__ int Config;
#endif

extern "C" __device__ int mismatch(int *p) {
#ifdef WRITES_CONFIG
  if (p[0] > 100)
    Config = 1;
#endif
  return int(Config) * 100 + Other;
}

// Config 14 and Other 7.
// GEN: {{^}}result[0] = 1407{{$}}
// NATIVE: llvm-inputgen-gpu: error: image '{{.*}}' does not match the record: input global 'Config' of 4 bytes is not an input global of the image: it is missing, has another size, has an initializer, or the program writes it
// NOT-INPUT: llvm-inputgen-gpu: error: input global 'Config' of the record is not an input global of image '{{.*}}': it is missing, has an initializer, or the program writes it
// RESIZED: llvm-inputgen-gpu: error: input global 'Config' of the record has 4 bytes, and 8 in image '{{.*}}'
// NO-RESULT-NOT: result
// REP: {{^}}replay result[0] = 1407{{$}}
