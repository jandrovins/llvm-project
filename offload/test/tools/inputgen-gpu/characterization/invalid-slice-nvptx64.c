// An image whose entry returns without touching the factory must be rejected
// by the driver in both modes. No factory layout is used in this test image.
// RUN: %inputgen-gpu-build read -O0 %s %t.good
// RUN: llc -mtriple=nvptx64-nvidia-cuda -mcpu=%inputgen-gpu-nvptx-arch -filetype=asm %S/Inputs/no-slice.ll -o %t.ptx
// RUN: ptxas -arch=%inputgen-gpu-nvptx-arch %t.ptx -o %t.image
// RUN: %inputgen-gpu generate %t.good.generate --inputgen-data=%t.record
// RUN: cp %t.record %t.original
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu replay-checked %t.image --inputgen-data=%t.record > %t.out 2>&1
// RUN: FileCheck %s < %t.out
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.image --inputgen-data=%t.record > %t.out 2>&1
// RUN: FileCheck %s < %t.out
// RUN: cmp %t.original %t.record
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate %t.image --inputgen-data=%t.absent > %t.out 2>&1
// RUN: FileCheck %s < %t.out
// RUN: not test -e %t.absent
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// CHECK: {{^}}llvm-inputgen-gpu: error: device GPU thread 0 has an invalid factory slice{{$}}
// CHECK-NOT: {{.}}

int read(int *P) { return *P; }
