// Pointer fields in ordinary memory retain the addresses the program gives
// them, including null and interior pointers. A helper obscures the slot's
// provenance, so callbacks must filter it at run time at either optimization.
// RUN: %inputgen-gpu-build ordinary_pointers -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --objects-per-thread=1 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build ordinary_pointers -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --objects-per-thread=1 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 111{{$}}
// REP: {{^}}replay result[0] = 111{{$}}

static int GlobalValues[] = {31, 47};
static int *GlobalPointer = GlobalValues + 1;

static __attribute__((noinline)) int fromSlot(int *volatile *Slot) {
  int *Value = *Slot;
  return Value ? *Value : 0;
}

int ordinary_pointers(void) {
  int Local = 17;
  int *volatile Slot = &Local;
  int Sum = fromSlot(&Slot);
  Slot = 0;
  Sum += fromSlot(&Slot);
  Slot = GlobalValues + 1;
  Sum += fromSlot(&Slot);
  return Sum + fromSlot(&GlobalPointer);
}
