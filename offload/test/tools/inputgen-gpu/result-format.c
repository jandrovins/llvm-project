// Results print by kind: integers as signed 64-bit values, extended as the
// return attribute says (unsigned char and bool are zero-extended), float with
// %.9g and double with %.17g, the shortest formats that read back exactly. An
// unsigned int has no attribute, so a value above INT_MAX prints as negative.
// Seed 0 gives every argument the integer 15 or the floating-point 11.9375.
// RUN: %inputgen-gpu-build negative -O0 %s %t.negative
// RUN: %inputgen-gpu generate --seed=0 %t.negative.image --inputgen-data=%t.negative.record | FileCheck %s --check-prefix=NEGATIVE-GEN
// RUN: %inputgen-gpu replay %t.negative.image --inputgen-data=%t.negative.record | FileCheck %s --check-prefix=NEGATIVE-REP
// RUN: %inputgen-gpu-build wrapped -O0 %s %t.wrapped
// RUN: %inputgen-gpu generate --seed=0 %t.wrapped.image --inputgen-data=%t.wrapped.record | FileCheck %s --check-prefix=WRAPPED-GEN
// RUN: %inputgen-gpu replay %t.wrapped.image --inputgen-data=%t.wrapped.record | FileCheck %s --check-prefix=WRAPPED-REP
// RUN: %inputgen-gpu-build narrow -O0 %s %t.narrow
// RUN: %inputgen-gpu generate --seed=0 %t.narrow.image --inputgen-data=%t.narrow.record | FileCheck %s --check-prefix=NARROW-GEN
// RUN: %inputgen-gpu replay %t.narrow.image --inputgen-data=%t.narrow.record | FileCheck %s --check-prefix=NARROW-REP
// RUN: %inputgen-gpu-build small -O0 %s %t.small
// RUN: %inputgen-gpu generate --seed=0 %t.small.image --inputgen-data=%t.small.record | FileCheck %s --check-prefix=SMALL-GEN
// RUN: %inputgen-gpu replay %t.small.image --inputgen-data=%t.small.record | FileCheck %s --check-prefix=SMALL-REP
// RUN: %inputgen-gpu-build tenth -O0 %s %t.tenth
// RUN: %inputgen-gpu generate --seed=0 %t.tenth.image --inputgen-data=%t.tenth.record | FileCheck %s --check-prefix=TENTH-GEN
// RUN: %inputgen-gpu replay %t.tenth.image --inputgen-data=%t.tenth.record | FileCheck %s --check-prefix=TENTH-REP
// RUN: %inputgen-gpu-build precise -O0 %s %t.precise
// RUN: %inputgen-gpu generate --seed=0 %t.precise.image --inputgen-data=%t.precise.record | FileCheck %s --check-prefix=PRECISE-GEN
// RUN: %inputgen-gpu replay %t.precise.image --inputgen-data=%t.precise.record | FileCheck %s --check-prefix=PRECISE-REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// NEGATIVE-GEN: {{^}}result[0] = -15{{$}}
// NEGATIVE-REP: {{^}}replay result[0] = -15{{$}}
// WRAPPED-GEN: {{^}}result[0] = -15{{$}}
// WRAPPED-REP: {{^}}replay result[0] = -15{{$}}
// NARROW-GEN: {{^}}result[0] = 215{{$}}
// NARROW-REP: {{^}}replay result[0] = 215{{$}}
// SMALL-GEN: {{^}}result[0] = -15{{$}}
// SMALL-REP: {{^}}replay result[0] = -15{{$}}
// TENTH-GEN: {{^}}result[0] = 1.19375002{{$}}
// TENTH-REP: {{^}}replay result[0] = 1.19375002{{$}}
// PRECISE-GEN: {{^}}result[0] = 1.1937500000000001{{$}}
// PRECISE-REP: {{^}}replay result[0] = 1.1937500000000001{{$}}

int negative(int A) { return -A; }
unsigned wrapped(unsigned A) { return 0u - A; }
unsigned char narrow(unsigned char A) { return 200 + A; }
signed char small(signed char A) { return -A; }
float tenth(float A) { return A / 10.0f; }
double precise(double A) { return A / 10.0; }
