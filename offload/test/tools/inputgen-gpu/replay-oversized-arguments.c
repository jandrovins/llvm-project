// Replay an image whose arguments do not fit the recorded object size. Today the
// device stops without recording an error and the host sees a valid slice, so the
// driver prints nothing and exits 0: a mismatch that looks like success. This pins
// that behaviour so that it can be decided on; a fix should change OVERSIZED to
// expect an error.
//
// RUN: %inputgen-gpu-build recorded -O0 %s %t.recorded
// RUN: %inputgen-gpu-build larger -O0 %s %t.larger
//
// Larger arguments that still fit an object are diagnosed.
// RUN: %inputgen-gpu generate %t.recorded.image --inputgen-data %t.fits | FileCheck --check-prefix=GENERATE %s
// RUN: %not %inputgen-gpu replay %t.larger.image --inputgen-data %t.fits 2>&1 | FileCheck --check-prefix=FITS %s
//
// Larger arguments that do not fit are not. There is no %not on this replay.
// RUN: %inputgen-gpu generate %t.recorded.image --inputgen-data %t.small --object-bytes=8 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.larger.image --inputgen-data %t.small > %t.out 2>&1
// RUN: FileCheck --allow-empty --check-prefix=OVERSIZED %s < %t.out
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GENERATE: result[0] = 9
// FITS: device GPU thread 0 reported InputGen factory error 1
// OVERSIZED-NOT: {{.}}

int recorded(int *P) { return *P; }

long larger(long A, long B) { return A + B; }
