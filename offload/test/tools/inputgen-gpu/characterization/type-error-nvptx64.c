// NVPTX address space 6 has 32-bit pointers. A pointer of that type loaded
// from generic object data reported TYPE before the user load executed; since
// pointer tokens (virtual-pointers-simple), a load of a pointer
// outside the generic and global address spaces from memory that may be input
// is rejected when the image is built, as InputGen never makes such a pointer.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=recorded %t.bc -o %t.recorded.bc
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %t.recorded.bc -o %t.recorded.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.recorded.ptx -o %t.recorded.image
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=wrong_width %t.bc -S -o - 2>&1 | FileCheck %s --check-prefix=REJECT
// RUN: %inputgen-gpu generate --seed=0 %t.recorded.image --inputgen-data %t.record | FileCheck %s --check-prefix=GEN
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// GEN: {{^}}result[0] = 12{{$}}
// REJECT: warning: InputGen GPU does not support reading a pointer outside the generic and global address spaces from memory that may be input in 'wrong_width'
// REJECT-NOT: define {{.*}} @__ig_entry(

int recorded(int *P) { return *P; }

typedef int __attribute__((address_space(6))) *ShortPointer;
int wrong_width(ShortPointer *P) { return *P != (ShortPointer)0; }
