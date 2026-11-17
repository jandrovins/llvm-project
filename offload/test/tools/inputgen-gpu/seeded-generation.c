// The seed and the value ranges decide the generated input: the same seed gives
// the same record, another seed or range a different one, and the defaults are
// seed 0, integers 0 to 16 and floating-point values -16 to 16. Each thread uses
// the seed plus its thread index, so threads read different values, and replay
// gives each thread what it generated.
//
// RUN: %inputgen-gpu-build sum -O0 %s %t
// RUN: %inputgen-gpu generate %t.generate --seed=3 --num-teams=2 --num-threads=2 --inputgen-data %t.three | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.generate --inputgen-data %t.three | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu generate %t.generate --seed=3 --num-teams=2 --num-threads=2 --inputgen-data %t.again
// RUN: cmp %t.three %t.again
// RUN: %inputgen-gpu generate %t.generate --seed=4 --num-teams=2 --num-threads=2 --inputgen-data %t.four
// RUN: not cmp -s %t.three %t.four
// RUN: %inputgen-gpu generate %t.generate --num-teams=2 --num-threads=2 --inputgen-data %t.default
// RUN: %inputgen-gpu generate %t.generate --seed=0 --num-teams=2 --num-threads=2 --inputgen-data %t.zero
// RUN: cmp %t.default %t.zero
// RUN: %inputgen-gpu generate %t.generate --seed=0 --int-min=0 --int-max=16 --float-min=-16 --float-max=16 --num-teams=2 --num-threads=2 --inputgen-data %t.explicit
// RUN: cmp %t.default %t.explicit
//
// A range changes the values; replay ignores the range options.
// RUN: %inputgen-gpu generate %t.generate --seed=3 --int-min=100 --int-max=100 --num-teams=2 --num-threads=2 --inputgen-data %t.hundred | FileCheck --check-prefix=HUNDRED %s
// RUN: not cmp -s %t.three %t.hundred
// RUN: %inputgen-gpu replay %t.generate --int-min=0 --int-max=1 --inputgen-data %t.hundred | FileCheck --check-prefix=HUNDRED %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// With seed 3, thread 0 reads 8 + 11 + 11 + 11, and the other threads use seeds
// 4, 5 and 6.
//
// GENERATE:      {{^}}result[0] = 41{{$}}
// GENERATE-NEXT: {{^}}result[1] = 22{{$}}
// GENERATE-NEXT: {{^}}result[2] = 43{{$}}
// GENERATE-NEXT: {{^}}result[3] = 19{{$}}
//
// REPLAY:      {{^}}replay result[0] = 41{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 22{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 43{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 19{{$}}

// Every integer is 100.
// HUNDRED-COUNT-4: result[{{[0-3]}}] = 400{{$}}

long sum(const int *Values) {
  return Values[0] + Values[1] + Values[2] + Values[3];
}
