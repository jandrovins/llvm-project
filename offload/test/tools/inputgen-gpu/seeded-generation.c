// The seed and the value ranges decide the generated input: the same seed gives
// the same record, another seed or range a different one, and the defaults are
// seed 0, integers 0 to 16 and floating-point values -16 to 16. Every thread
// draws from the same seed and shares the argument, reading its own four
// elements of it, so threads read different values, and replay gives each
// thread what it generated.
//
// RUN: %inputgen-gpu-build sum -O0 %s %t
// RUN: %inputgen-gpu generate %t.generate --seed=3 --num-teams=2 --num-threads=2 --inputgen-data %t.three | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.replay --inputgen-data %t.three | FileCheck --check-prefix=REPLAY %s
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
// RUN: %inputgen-gpu replay %t.replay --int-min=0 --int-max=1 --inputgen-data %t.hundred | FileCheck --check-prefix=HUNDRED %s
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// The values are what seed 3 gives, not derived by hand.
//
// GENERATE:      {{^}}result[0] = 30{{$}}
// GENERATE-NEXT: {{^}}result[1] = 25{{$}}
// GENERATE-NEXT: {{^}}result[2] = 17{{$}}
// GENERATE-NEXT: {{^}}result[3] = 33{{$}}
//
// REPLAY:      {{^}}replay result[0] = 30{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 25{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 17{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 33{{$}}

// Every integer is 100.
// HUNDRED-COUNT-4: result[{{[0-3]}}] = 400{{$}}

#include "apps/gpu-thread-id.h"

long sum(const int *Values) {
  Values += 4 * (GPU_TEAM_ID() * 2 + GPU_THREAD_ID());
  return Values[0] + Values[1] + Values[2] + Values[3];
}
