// Device printf reads a pointer from its argument buffer. Both strings are
// program literals and the integer next to the string is a generated input.
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build print_string -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --int-min=7 --int-max=7 | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.o0.generate | FileCheck %s
// RUN: %inputgen-gpu replay %t.o0.replay | FileCheck %s
// RUN: %inputgen-gpu-build print_string -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --int-min=7 --int-max=7 | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.o2.generate | FileCheck %s
// RUN: %inputgen-gpu replay %t.o2.replay | FileCheck %s
// CHECK: {{^}}odd=7{{$}}

int printf(const char *, ...);

int print_string(int *P) {
  int Value = *P;
  const char *Name = Value & 1 ? "odd" : "even";
  printf("%s=%d\n", Name, Value);
  return Value;
}
