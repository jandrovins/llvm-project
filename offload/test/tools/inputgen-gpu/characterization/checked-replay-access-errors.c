// These replays deliberately use another instrumented function with the same
// argument ABI. They characterize CHECKED replay: retain that mode when native
// replay is added. Loads, stores and memset past an object's data are error 3,
// and a failed replay leaves its input record intact.
// RUN: %inputgen-gpu-build recorded -O0 %s %t.recorded
// RUN: %inputgen-gpu-build bad_load -O0 %s %t.load
// RUN: %inputgen-gpu-build bad_store -O0 %s %t.store
// RUN: %inputgen-gpu-build bad_memset -O0 %s %t.memset
// RUN: %inputgen-gpu generate %t.recorded.generate --object-bytes=64 --int-min=7 --int-max=7 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: cp %t.record %t.original
// RUN: %not %inputgen-gpu replay-checked %t.load.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: cmp %t.original %t.record
// RUN: %not %inputgen-gpu replay-checked %t.store.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: cmp %t.original %t.record
// RUN: %not %inputgen-gpu replay-checked %t.memset.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: cmp %t.original %t.record
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 7{{$}}
// ERROR: device GPU thread 0 reported InputGen factory error 3

int recorded(int *P) { return P[0]; }
int bad_load(int *P) { return P[16]; }
int bad_store(int *P) {
  P[16] = 9;
  return 0;
}
int bad_memset(int *P) {
  __builtin_memset(P + 15, 0, 8);
  return 0;
}
