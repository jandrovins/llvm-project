// printf passes a format string and a local buffer to vprintf, which the pass
// does not instrument. Neither may point into the factory, so the program is
// accepted, and generate, replay and checked replay all print the same line
// and result. The values are what seed 0 gives.
// RUN: %inputgen-gpu-build print_input -O0 %s %t.O0
// RUN: %inputgen-gpu generate %t.O0.generate --seed=0 --inputgen-data=%t.O0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build print_input -O2 %s %t.O2
// RUN: %inputgen-gpu generate %t.O2.generate --seed=0 --inputgen-data=%t.O2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | FileCheck %s --check-prefix=REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}v=12{{$}}
// GEN: {{^}}result[0] = 13{{$}}
// REP: {{^}}v=12{{$}}
// REP: {{^}}replay result[0] = 13{{$}}

int printf(const char *, ...);

int print_input(int *p) {
  printf("v=%d\n", p[0]);
  return p[0] + 1;
}
