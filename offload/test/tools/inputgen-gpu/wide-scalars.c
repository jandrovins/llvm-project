// 128-bit integer arguments and results, in generate, native replay and
// checked replay, at -O0 and -O2. A result prints as its full signed decimal
// value, also beyond 64 bits. Seed 0 and integers -50 to 50 give the two GPU
// threads the values below; each mode prints the same. The first entry is the
// probe that was rejected before 128-bit integers were supported.
// RUN: %inputgen-gpu-build shifted -O0 %s %t.shifted.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.shifted.o0.generate --inputgen-data=%t.shifted.o0.record | FileCheck %s --check-prefix=SHIFTED
// RUN: %inputgen-gpu replay %t.shifted.o0.replay --inputgen-data=%t.shifted.o0.record | FileCheck %s --check-prefix=SHIFTED
// RUN: %inputgen-gpu replay-checked %t.shifted.o0.generate --inputgen-data=%t.shifted.o0.record | FileCheck %s --check-prefix=SHIFTED
// RUN: %inputgen-gpu-build shifted -O2 %s %t.shifted.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.shifted.o2.generate --inputgen-data=%t.shifted.o2.record | FileCheck %s --check-prefix=SHIFTED
// RUN: %inputgen-gpu replay %t.shifted.o2.replay --inputgen-data=%t.shifted.o2.record | FileCheck %s --check-prefix=SHIFTED
// RUN: %inputgen-gpu replay-checked %t.shifted.o2.generate --inputgen-data=%t.shifted.o2.record | FileCheck %s --check-prefix=SHIFTED
// RUN: %inputgen-gpu-build above -O0 %s %t.above.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.above.o0.generate --inputgen-data=%t.above.o0.record | FileCheck %s --check-prefix=ABOVE
// RUN: %inputgen-gpu replay %t.above.o0.replay --inputgen-data=%t.above.o0.record | FileCheck %s --check-prefix=ABOVE
// RUN: %inputgen-gpu replay-checked %t.above.o0.generate --inputgen-data=%t.above.o0.record | FileCheck %s --check-prefix=ABOVE
// RUN: %inputgen-gpu-build above -O2 %s %t.above.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.above.o2.generate --inputgen-data=%t.above.o2.record | FileCheck %s --check-prefix=ABOVE
// RUN: %inputgen-gpu replay %t.above.o2.replay --inputgen-data=%t.above.o2.record | FileCheck %s --check-prefix=ABOVE
// RUN: %inputgen-gpu replay-checked %t.above.o2.generate --inputgen-data=%t.above.o2.record | FileCheck %s --check-prefix=ABOVE
// RUN: %inputgen-gpu-build below -O0 %s %t.below.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.below.o0.generate --inputgen-data=%t.below.o0.record | FileCheck %s --check-prefix=BELOW
// RUN: %inputgen-gpu replay %t.below.o0.replay --inputgen-data=%t.below.o0.record | FileCheck %s --check-prefix=BELOW
// RUN: %inputgen-gpu replay-checked %t.below.o0.generate --inputgen-data=%t.below.o0.record | FileCheck %s --check-prefix=BELOW
// RUN: %inputgen-gpu-build below -O2 %s %t.below.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.below.o2.generate --inputgen-data=%t.below.o2.record | FileCheck %s --check-prefix=BELOW
// RUN: %inputgen-gpu replay %t.below.o2.replay --inputgen-data=%t.below.o2.record | FileCheck %s --check-prefix=BELOW
// RUN: %inputgen-gpu replay-checked %t.below.o2.generate --inputgen-data=%t.below.o2.record | FileCheck %s --check-prefix=BELOW
// RUN: %inputgen-gpu-build identity -O0 %s %t.identity.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.identity.o0.generate --inputgen-data=%t.identity.o0.record | FileCheck %s --check-prefix=IDENTITY
// RUN: %inputgen-gpu replay %t.identity.o0.replay --inputgen-data=%t.identity.o0.record | FileCheck %s --check-prefix=IDENTITY
// RUN: %inputgen-gpu replay-checked %t.identity.o0.generate --inputgen-data=%t.identity.o0.record | FileCheck %s --check-prefix=IDENTITY
// RUN: %inputgen-gpu-build identity -O2 %s %t.identity.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=50 --num-threads=2 %t.identity.o2.generate --inputgen-data=%t.identity.o2.record | FileCheck %s --check-prefix=IDENTITY
// RUN: %inputgen-gpu replay %t.identity.o2.replay --inputgen-data=%t.identity.o2.record | FileCheck %s --check-prefix=IDENTITY
// RUN: %inputgen-gpu replay-checked %t.identity.o2.generate --inputgen-data=%t.identity.o2.record | FileCheck %s --check-prefix=IDENTITY
//
// Negative generated values are sign-extended to 128 bits.
// RUN: %inputgen-gpu generate --seed=0 --int-min=-50 --int-max=-1 --num-threads=2 %t.identity.o2.generate --inputgen-data=%t.negative.record | FileCheck %s --check-prefix=NEGATIVE
// RUN: %inputgen-gpu replay %t.identity.o2.replay --inputgen-data=%t.negative.record | FileCheck %s --check-prefix=NEGATIVE
// RUN: %inputgen-gpu replay-checked %t.identity.o2.generate --inputgen-data=%t.negative.record | FileCheck %s --check-prefix=NEGATIVE
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// Each mode prints both threads' results, with or without "replay ".
// SHIFTED: {{^(replay )?}}result[0] = 2{{$}}
// SHIFTED-NEXT: {{^(replay )?}}result[1] = 2{{$}}
// ABOVE: {{^(replay )?}}result[0] = 12986507827891524337671{{$}}
// ABOVE-NEXT: {{^(replay )?}}result[1] = 11805916207174113034247{{$}}
// BELOW: {{^(replay )?}}result[0] = -14167099448608935641091{{$}}
// BELOW-NEXT: {{^(replay )?}}result[1] = -12986507827891524337667{{$}}
// IDENTITY: {{^(replay )?}}result[0] = 11{{$}}
// IDENTITY-NEXT: {{^(replay )?}}result[1] = 10{{$}}
// NEGATIVE: {{^(replay )?}}result[0] = -29{{$}}
// NEGATIVE-NEXT: {{^(replay )?}}result[1] = -6{{$}}

// The probe: a value read through a pointer, shifted, returned as a long.
long shifted(__int128 *P) { return (long)(P[0] >> 3); }

// 2^70 times a non-negative value, above 2^64.
__int128 above(__int128 X) {
  __int128 Positive = X < 0 ? -X : X;
  return Positive * ((__int128)1 << 70) + 7;
}

// Below -2^64, by subtraction, so no negative value is shifted.
__int128 below(__int128 X) {
  __int128 Positive = X < 0 ? -X : X;
  return (__int128)0 - (Positive + 1) * ((__int128)1 << 70) - 3;
}

__int128 identity(__int128 X) { return X; }
