// The seed decides the generated input: the same seed gives the same record,
// another seed a different one, and the default is seed 0. Each thread uses
// the seed plus its thread index, so threads read different values, and replay
// gives each thread what it generated.
//
// RUN: %inputgen-gpu-build sum -O0 %s %t
// RUN: %inputgen-gpu generate %t.image --seed=3 --num-teams=2 --num-threads=2 --inputgen-data %t.three | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.image --inputgen-data %t.three | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu generate %t.image --seed=3 --num-teams=2 --num-threads=2 --inputgen-data %t.again
// RUN: cmp %t.three %t.again
// RUN: %inputgen-gpu generate %t.image --seed=4 --num-teams=2 --num-threads=2 --inputgen-data %t.four
// RUN: not cmp -s %t.three %t.four
// RUN: %inputgen-gpu generate %t.image --num-teams=2 --num-threads=2 --inputgen-data %t.default
// RUN: %inputgen-gpu generate %t.image --seed=0 --num-teams=2 --num-threads=2 --inputgen-data %t.zero
// RUN: cmp %t.default %t.zero
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// With seed 3, thread 0 reads 1 + 10 + 12 + 10, and the other threads use seeds
// 4, 5 and 6.
//
// GENERATE:      {{^}}result[0] = 33{{$}}
// GENERATE-NEXT: {{^}}result[1] = 42{{$}}
// GENERATE-NEXT: {{^}}result[2] = 36{{$}}
// GENERATE-NEXT: {{^}}result[3] = 32{{$}}
//
// REPLAY:      {{^}}replay result[0] = 33{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 42{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 36{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 32{{$}}

long sum(const int *Values) {
  return Values[0] + Values[1] + Values[2] + Values[3];
}
