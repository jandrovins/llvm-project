// Changing a token's protected check bits must give error 6 on use.
//
// RUN: %inputgen-gpu-build bad_check -O0 %s %t.check.o0
// RUN: %not %inputgen-gpu generate %t.check.o0.generate --inputgen-data=%t.check.o0.record 2>&1 | FileCheck %s --check-prefix=POINTER
// RUN: %inputgen-gpu-build bad_check -O2 %s %t.check.o2
// RUN: %not %inputgen-gpu generate %t.check.o2.generate --inputgen-data=%t.check.o2.record 2>&1 | FileCheck %s --check-prefix=POINTER
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// POINTER: reported InputGen factory error 6
// POINTER-NOT: result[

int bad_check(int *P) {
  return *(volatile int *)((unsigned long)P ^ (1ul << 34));
}
