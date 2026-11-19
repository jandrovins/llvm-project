// A pointer obtained from a field can move outside its object and come back
// before the next access. A one-past pointer can be compared and moved back
// to the last element. Only the loaded values and same-object comparisons
// matter, so this works with either pointer representation.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build pointer_arithmetic '-O0 -fwrapv-pointer' %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --object-bytes=64 | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o0.generate | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay %t.o0.replay | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu-build pointer_arithmetic '-O2 -fwrapv-pointer' %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --object-bytes=64 | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o2.generate | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay %t.o2.replay | FileCheck %s --check-prefix=REPLAY
// GEN: {{^}}result[0] = 173{{$}}
// REPLAY: {{^}}replay result[0] = 173{{$}}

// -fwrapv-pointer makes Clang emit a plain GEP for the excursion before
// the base. Keep the intermediate pointer across a call even at -O2.
__attribute__((noinline)) static volatile int *advance(volatile int *P, int N) {
  return P + N;
}

int pointer_arithmetic(volatile int *volatile *Slot) {
  volatile int *P = *Slot;
  P[0] = 23;
  P[15] = 5;
  volatile int *End = P + 16;
  volatile int *Before = advance(P, -4);
  volatile int *Again = advance(Before, 4);
  return *Again + 10 * End[-1] + 100 * (End > Again && End - Again == 16);
}
