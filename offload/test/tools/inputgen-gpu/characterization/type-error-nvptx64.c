// NVPTX address space 6 has 32-bit pointers. A pointer of that type loaded
// from generic object data reports TYPE before the user load executes.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=recorded %t.bc -o %t.recorded.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.recorded.bc -o %t.recorded.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.recorded.ptx -o %t.recorded.image
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=wrong_width %t.bc -o %t.wrong.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.wrong.bc -o %t.wrong.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.wrong.ptx -o %t.wrong.image
// RUN: %inputgen-gpu generate --seed=0 %t.recorded.image --inputgen-data %t.record | FileCheck %s --check-prefix=GEN
// RUN: %not %inputgen-gpu generate --seed=0 %t.wrong.image --inputgen-data %t.unused 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: %not %inputgen-gpu replay-checked %t.wrong.image --inputgen-data %t.record 2>&1 | FileCheck %s --check-prefix=TYPE
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// GEN: {{^}}result[0] = 12{{$}}
// TYPE: device GPU thread 0 reported InputGen factory error 5

int recorded(int *P) { return *P; }

typedef int __attribute__((address_space(6))) *ShortPointer;
int wrong_width(ShortPointer *P) { return *P != (ShortPointer)0; }
