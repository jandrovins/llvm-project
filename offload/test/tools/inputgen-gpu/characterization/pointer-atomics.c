// The first exchange initializes an unread pointer field. A failed compare
// exchange returns the stored interior pointer, and a successful one updates
// the field. Check the pointed-to values in all three modes.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build pointer_atomics -O2 %s %t
// RUN: %inputgen-gpu generate --int-min=7 --int-max=7 %t.generate | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.generate | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay %t.replay | FileCheck %s --check-prefix=REPLAY
// GEN: {{^}}result[0] = 71119{{$}}
// REPLAY: {{^}}replay result[0] = 71119{{$}}

int pointer_atomics(int **Slot, int *Replacement) {
  int *Original = __atomic_exchange_n(Slot, Replacement + 1, __ATOMIC_RELAXED);
  int First = *Original;
  Replacement[0] = 9;
  Replacement[1] = 11;

  int *Expected = Original;
  int Unexpected = __atomic_compare_exchange_n(Slot, &Expected, Replacement, 0,
                                                __ATOMIC_RELAXED,
                                                __ATOMIC_RELAXED);
  int Readback = *Expected;
  int Swapped = __atomic_compare_exchange_n(Slot, &Expected, Replacement, 0,
                                           __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  return 10000 * First + 1000 * Unexpected + 100 * Readback + 10 * Swapped +
         **Slot;
}
