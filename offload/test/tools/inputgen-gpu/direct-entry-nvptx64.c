// Build an NVPTX64 direct-entry images, generate and replay, from the shared reduction source.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=generate -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=vvv_foo %t.bc -o %t.generate.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.generate.bc -o %t.generate.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.generate.ptx -o %t.generate
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=vvv_foo %t.bc -o %t.replay.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.replay.bc -o %t.replay.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.replay.ptx -o %t.replay
// RUN: %not %inputgen-gpu replay %t.replay --inputgen-data %t.missing 2>&1 | FileCheck --check-prefix=MISSING-DATA %S/direct-entry-reduction.h
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=1 --num-threads=1 --objects-per-thread=3 | FileCheck --check-prefix=GENERATE %S/direct-entry-reduction.h
// RUN: test -s %t.inputgen
// RUN: %inputgen-gpu replay %t.replay --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %S/direct-entry-reduction.h
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.no-such-dir/value 2>&1 | FileCheck --check-prefix=OUTPUT-ERROR %S/direct-entry-reduction.h

// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

#include "direct-entry-reduction.h"
