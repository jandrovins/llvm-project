// Half and 128-bit integer arguments and results, in generate, native replay
// and checked replay, at -O0 and -O2. A result prints as its full signed decimal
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
// Halves: generated from -20 to 20 (-20 to -1 for negative_zero), printed with
// five significant digits, which read back to the same half.
// RUN: %inputgen-gpu-build doubled -O0 %s %t.doubled.o0
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.doubled.o0.generate --inputgen-data=%t.doubled.o0.record | FileCheck %s --check-prefix=DOUBLED
// RUN: %inputgen-gpu replay %t.doubled.o0.replay --inputgen-data=%t.doubled.o0.record | FileCheck %s --check-prefix=DOUBLED
// RUN: %inputgen-gpu replay-checked %t.doubled.o0.generate --inputgen-data=%t.doubled.o0.record | FileCheck %s --check-prefix=DOUBLED
// RUN: %inputgen-gpu-build doubled -O2 %s %t.doubled.o2
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.doubled.o2.generate --inputgen-data=%t.doubled.o2.record | FileCheck %s --check-prefix=DOUBLED
// RUN: %inputgen-gpu replay %t.doubled.o2.replay --inputgen-data=%t.doubled.o2.record | FileCheck %s --check-prefix=DOUBLED
// RUN: %inputgen-gpu replay-checked %t.doubled.o2.generate --inputgen-data=%t.doubled.o2.record | FileCheck %s --check-prefix=DOUBLED
// RUN: %inputgen-gpu-build half_identity -O0 %s %t.half_identity.o0
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.half_identity.o0.generate --inputgen-data=%t.half_identity.o0.record | FileCheck %s --check-prefix=HALF-IDENTITY
// RUN: %inputgen-gpu replay %t.half_identity.o0.replay --inputgen-data=%t.half_identity.o0.record | FileCheck %s --check-prefix=HALF-IDENTITY
// RUN: %inputgen-gpu replay-checked %t.half_identity.o0.generate --inputgen-data=%t.half_identity.o0.record | FileCheck %s --check-prefix=HALF-IDENTITY
// RUN: %inputgen-gpu-build half_identity -O2 %s %t.half_identity.o2
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.half_identity.o2.generate --inputgen-data=%t.half_identity.o2.record | FileCheck %s --check-prefix=HALF-IDENTITY
// RUN: %inputgen-gpu replay %t.half_identity.o2.replay --inputgen-data=%t.half_identity.o2.record | FileCheck %s --check-prefix=HALF-IDENTITY
// RUN: %inputgen-gpu replay-checked %t.half_identity.o2.generate --inputgen-data=%t.half_identity.o2.record | FileCheck %s --check-prefix=HALF-IDENTITY
// RUN: %inputgen-gpu-build third -O0 %s %t.third.o0
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.third.o0.generate --inputgen-data=%t.third.o0.record | FileCheck %s --check-prefix=THIRD
// RUN: %inputgen-gpu replay %t.third.o0.replay --inputgen-data=%t.third.o0.record | FileCheck %s --check-prefix=THIRD
// RUN: %inputgen-gpu replay-checked %t.third.o0.generate --inputgen-data=%t.third.o0.record | FileCheck %s --check-prefix=THIRD
// RUN: %inputgen-gpu-build third -O2 %s %t.third.o2
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.third.o2.generate --inputgen-data=%t.third.o2.record | FileCheck %s --check-prefix=THIRD
// RUN: %inputgen-gpu replay %t.third.o2.replay --inputgen-data=%t.third.o2.record | FileCheck %s --check-prefix=THIRD
// RUN: %inputgen-gpu replay-checked %t.third.o2.generate --inputgen-data=%t.third.o2.record | FileCheck %s --check-prefix=THIRD
// RUN: %inputgen-gpu-build negative_zero -O0 %s %t.negative_zero.o0
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=-1 --num-threads=2 %t.negative_zero.o0.generate --inputgen-data=%t.negative_zero.o0.record | FileCheck %s --check-prefix=NEGATIVE-ZERO
// RUN: %inputgen-gpu replay %t.negative_zero.o0.replay --inputgen-data=%t.negative_zero.o0.record | FileCheck %s --check-prefix=NEGATIVE-ZERO
// RUN: %inputgen-gpu replay-checked %t.negative_zero.o0.generate --inputgen-data=%t.negative_zero.o0.record | FileCheck %s --check-prefix=NEGATIVE-ZERO
// RUN: %inputgen-gpu-build negative_zero -O2 %s %t.negative_zero.o2
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=-1 --num-threads=2 %t.negative_zero.o2.generate --inputgen-data=%t.negative_zero.o2.record | FileCheck %s --check-prefix=NEGATIVE-ZERO
// RUN: %inputgen-gpu replay %t.negative_zero.o2.replay --inputgen-data=%t.negative_zero.o2.record | FileCheck %s --check-prefix=NEGATIVE-ZERO
// RUN: %inputgen-gpu replay-checked %t.negative_zero.o2.generate --inputgen-data=%t.negative_zero.o2.record | FileCheck %s --check-prefix=NEGATIVE-ZERO
// RUN: %inputgen-gpu-build largest -O0 %s %t.largest.o0
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.largest.o0.generate --inputgen-data=%t.largest.o0.record | FileCheck %s --check-prefix=LARGEST
// RUN: %inputgen-gpu replay %t.largest.o0.replay --inputgen-data=%t.largest.o0.record | FileCheck %s --check-prefix=LARGEST
// RUN: %inputgen-gpu replay-checked %t.largest.o0.generate --inputgen-data=%t.largest.o0.record | FileCheck %s --check-prefix=LARGEST
// RUN: %inputgen-gpu-build largest -O2 %s %t.largest.o2
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.largest.o2.generate --inputgen-data=%t.largest.o2.record | FileCheck %s --check-prefix=LARGEST
// RUN: %inputgen-gpu replay %t.largest.o2.replay --inputgen-data=%t.largest.o2.record | FileCheck %s --check-prefix=LARGEST
// RUN: %inputgen-gpu replay-checked %t.largest.o2.generate --inputgen-data=%t.largest.o2.record | FileCheck %s --check-prefix=LARGEST
// RUN: %inputgen-gpu-build tiny -O0 %s %t.tiny.o0
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.tiny.o0.generate --inputgen-data=%t.tiny.o0.record | FileCheck %s --check-prefix=TINY
// RUN: %inputgen-gpu replay %t.tiny.o0.replay --inputgen-data=%t.tiny.o0.record | FileCheck %s --check-prefix=TINY
// RUN: %inputgen-gpu replay-checked %t.tiny.o0.generate --inputgen-data=%t.tiny.o0.record | FileCheck %s --check-prefix=TINY
// RUN: %inputgen-gpu-build tiny -O2 %s %t.tiny.o2
// RUN: %inputgen-gpu generate --seed=0 --float-min=-20 --float-max=20 --num-threads=2 %t.tiny.o2.generate --inputgen-data=%t.tiny.o2.record | FileCheck %s --check-prefix=TINY
// RUN: %inputgen-gpu replay %t.tiny.o2.replay --inputgen-data=%t.tiny.o2.record | FileCheck %s --check-prefix=TINY
// RUN: %inputgen-gpu replay-checked %t.tiny.o2.generate --inputgen-data=%t.tiny.o2.record | FileCheck %s --check-prefix=TINY
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// Each mode prints both threads' results, with or without "replay ". The two
// threads share the launch's arguments, so they print the same value.
// SHIFTED: {{^(replay )?}}result[0] = 4{{$}}
// SHIFTED-NEXT: {{^(replay )?}}result[1] = 4{{$}}
// ABOVE: {{^(replay )?}}result[0] = 12986507827891524337671{{$}}
// ABOVE-NEXT: {{^(replay )?}}result[1] = 12986507827891524337671{{$}}
// BELOW: {{^(replay )?}}result[0] = -14167099448608935641091{{$}}
// BELOW-NEXT: {{^(replay )?}}result[1] = -14167099448608935641091{{$}}
// IDENTITY: {{^(replay )?}}result[0] = 11{{$}}
// IDENTITY-NEXT: {{^(replay )?}}result[1] = 11{{$}}
// NEGATIVE: {{^(replay )?}}result[0] = -29{{$}}
// NEGATIVE-NEXT: {{^(replay )?}}result[1] = -29{{$}}
// DOUBLED: {{^(replay )?}}result[0] = 1.5{{$}}
// DOUBLED-NEXT: {{^(replay )?}}result[1] = 1.5{{$}}
// HALF-IDENTITY: {{^(replay )?}}result[0] = -7.5625{{$}}
// HALF-IDENTITY-NEXT: {{^(replay )?}}result[1] = -7.5625{{$}}
// THIRD: {{^(replay )?}}result[0] = -2.5215{{$}}
// THIRD-NEXT: {{^(replay )?}}result[1] = -2.5215{{$}}
// NEGATIVE-ZERO: {{^(replay )?}}result[0] = -0{{$}}
// NEGATIVE-ZERO-NEXT: {{^(replay )?}}result[1] = -0{{$}}
// LARGEST: {{^(replay )?}}result[0] = 65504{{$}}
// LARGEST-NEXT: {{^(replay )?}}result[1] = 65504{{$}}
// TINY: {{^(replay )?}}result[0] = -7.2122e-06{{$}}
// TINY-NEXT: {{^(replay )?}}result[1] = -7.2122e-06{{$}}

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

// The half probe: a value read through a pointer, doubled, returned as float.
float doubled(_Float16 *P) { return (float)(P[0] * (_Float16)2); }

_Float16 half_identity(_Float16 X) { return X; }

// A third needs all five significant digits to read back.
_Float16 third(_Float16 X) { return X / (_Float16)3; }

// Negative zero, from a negative generated value.
_Float16 negative_zero(_Float16 X) { return X * (_Float16)0; }

// The largest finite half.
_Float16 largest(_Float16 X) { return X * (_Float16)0 + (_Float16)65504; }

// A subnormal half: 2^-20 times a sixteenth is a multiple of 2^-24.
_Float16 tiny(_Float16 X) { return X * (_Float16)0x1p-20; }
