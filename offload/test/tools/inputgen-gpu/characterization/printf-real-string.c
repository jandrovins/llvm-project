// Device printf reads a pointer from its argument buffer. Since
// virtual-pointers-simple printf is not supported (the Judge's M2), so a
// program printing a literal string and a generated integer is rejected in
// both images, at -O0 and -O2.
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O0 -emit-llvm -c %s -o %t.o0.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=print_string %t.o0.bc -S -o - 2>&1 | FileCheck %s
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=print_string %t.o0.bc -S -o - 2>&1 | FileCheck %s
// RUN: %clang --target=nvptx64-nvidia-cuda -march=%inputgen-gpu-nvptx-arch -nogpulib -nogpuinc -nostdlibinc -O2 -emit-llvm -c %s -o %t.o2.bc
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=print_string %t.o2.bc -S -o - 2>&1 | FileCheck %s
// RUN: opt -passes=inputgen-gpu -inputgen-gpu-image=replay -inputgen-gpu-runtime-bitcode=%inputgen-gpu-runtime-bc -inputgen-gpu-entry-function=print_string %t.o2.bc -S -o - 2>&1 | FileCheck %s
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-runtime
// CHECK: warning: InputGen GPU does not support calling 'vprintf', which it cannot instrument, in 'print_string'
// CHECK-NOT: define {{.*}}@__ig_

int printf(const char *, ...);

int print_string(int *P) {
  int Value = *P;
  const char *Name = Value & 1 ? "odd" : "even";
  printf("%s=%d\n", Name, Value);
  return Value;
}
