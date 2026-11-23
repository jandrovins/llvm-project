// Use the last store inside the object to make a record for the two stores
// past it. All three images read the same input before the store, so checked
// replay has every byte it needs. A store before the object is invalid; one
// after it makes generate run again with larger objects, but is an error in
// checked replay of the other record. The diagnostic number for a bounds
// error may change.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build store_at '-O0 -DINDEX=255' %s %t.last
// RUN: %inputgen-gpu-build store_at '-O0 -DINDEX=-1' %s %t.before
// RUN: %inputgen-gpu-build store_at '-O0 -DINDEX=256' %s %t.after
// RUN: %inputgen-gpu generate %t.last.generate --seed=0 --object-bytes=1024 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.last.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay %t.last.replay --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: rm -f %t.invalid
// RUN: %not %inputgen-gpu generate %t.before.generate --object-bytes=1024 --inputgen-data=%t.invalid 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: not test -e %t.invalid
// RUN: %inputgen-gpu generate %t.after.generate --object-bytes=1024 --inputgen-data=%t.after.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.after.replay --inputgen-data=%t.after.record | FileCheck %s --check-prefix=REP
// RUN: %not %inputgen-gpu replay-checked %t.before.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=ERROR
// RUN: %not %inputgen-gpu replay-checked %t.after.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=ERROR
// GEN: {{^}}result[0] = 5005{{$}}
// REP: {{^}}replay result[0] = 5005{{$}}
// ERROR: device GPU thread 0 reported InputGen factory error {{[1-9][0-9]*$}}

int store_at(int *P, int *Q) {
  int Before = Q[0];
  P[INDEX] = 5;
  return 1000 * Before + Q[0];
}
