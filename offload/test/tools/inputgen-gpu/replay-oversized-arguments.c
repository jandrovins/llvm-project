// Replaying an image whose arguments do not fit the recorded object size must
// fail, so that a script checking only the exit code notices: the replay
// image's kernel before it runs the program, and the generate image's too.
//
// RUN: %inputgen-gpu-build recorded -O0 %s %t.recorded
// RUN: %inputgen-gpu-build larger -O0 %s %t.larger
//
// Larger arguments that still fit an object.
// RUN: %inputgen-gpu generate --seed=0 %t.recorded.generate --inputgen-data %t.fits | FileCheck --check-prefix=GENERATE %s
// RUN: %not %inputgen-gpu replay %t.larger.replay --inputgen-data %t.fits 2>&1 | FileCheck --check-prefix=FITS %s
// RUN: %not %inputgen-gpu replay-checked %t.larger.generate --inputgen-data %t.fits 2>&1 | FileCheck --check-prefix=FITS %s
//
// Larger arguments that do not fit: 24 bytes in 16-byte objects.
// RUN: %inputgen-gpu generate --seed=0 %t.recorded.generate --inputgen-data %t.small --object-bytes=16 | FileCheck --check-prefix=GENERATE %s
// RUN: %not %inputgen-gpu replay %t.larger.replay --inputgen-data %t.small 2>&1 | FileCheck --check-prefix=FITS %s
// RUN: %not %inputgen-gpu replay-checked %t.larger.generate --inputgen-data %t.small 2>&1 | FileCheck --check-prefix=FITS %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GENERATE: result[0] = 12
// FITS: device GPU thread 0 reported InputGen factory error 1

int recorded(int *P) { return *P; }

long larger(long A, long B, long C) { return A + B + C; }
