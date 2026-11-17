// Build an AMDGPU direct-entry images, generate and replay, from the shared reduction source.
// RUN: %clang --target=amdgcn-amd-amdhsa -mcpu=%inputgen-gpu-amdgpu-arch -nogpulib -nogpuinc -nostdlibinc -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=generate -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=vvv_foo %t.bc -o %t.generate.bc
// RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=%inputgen-gpu-amdgpu-arch -filetype=obj %t.generate.bc -o %t.generate.o
// RUN: ld.lld -flavor gnu -shared %t.generate.o -o %t.generate
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=vvv_foo %t.bc -o %t.replay.bc
// RUN: llc -mtriple=amdgcn-amd-amdhsa -mcpu=%inputgen-gpu-amdgpu-arch -filetype=obj %t.replay.bc -o %t.replay.o
// RUN: ld.lld -flavor gnu -shared %t.replay.o -o %t.replay
// RUN: %not %inputgen-gpu replay %t.replay --inputgen-data %t.missing 2>&1 | FileCheck --check-prefix=MISSING-DATA %S/direct-entry-reduction.h
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=1 --num-threads=1 --objects-per-thread=3 | FileCheck --check-prefix=GENERATE %S/direct-entry-reduction.h
// RUN: test -s %t.inputgen
// RUN: %inputgen-gpu replay %t.replay --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %S/direct-entry-reduction.h
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.no-such-dir/value 2>&1 | FileCheck --check-prefix=OUTPUT-ERROR %S/direct-entry-reduction.h

// REQUIRES: amdgpu, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-amdgpu-image

#include "direct-entry-reduction.h"
