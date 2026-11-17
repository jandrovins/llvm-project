// Input globals on the GPU: CUDA __device__ variables with no value in the
// source that the program only reads are generated on the host before the
// launch, the same in every thread, and recorded by name; both replays write
// the recorded values back before the program runs. A __device__ variable with
// a value, and a counter the program writes, keep theirs. Two teams of three
// threads each print what they read, at -O0 and -O2; another seed gives other
// values, and the record names the input globals only.
// RUN: %inputgen-gpu-build globals '-O0 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --num-teams=2 --num-threads=3 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build globals '-O2 -x cuda --cuda-device-only --cuda-gpu-arch=%inputgen-gpu-nvptx-arch -nocudainc -nocudalib -Wno-unknown-cuda-version -include %S/Inputs/cuda-globals.h' %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --num-teams=2 --num-threads=3 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: grep -c Config %t.o2.record | FileCheck %s --check-prefix=NAMED
// RUN: grep -c Table %t.o2.record | FileCheck %s --check-prefix=NAMED
// RUN: not grep -c Fixed %t.o2.record
// RUN: not grep -c Counter %t.o2.record
// RUN: %inputgen-gpu generate %t.o2.generate --seed=1 --inputgen-data=%t.seeded | FileCheck %s --check-prefix=SEEDED
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.seeded | FileCheck %s --check-prefix=SEEDED-REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image

struct Params {
  int Count;
  double Scale;
};

__device__ int Config;
__device__ int Table[4];
__device__ struct Params P;
__device__ int Fixed = 7;
__device__ int Counter;

extern "C" __device__ long globals(int *p) {
  // Written, so not input: it keeps its 0 and is not recorded.
  __atomic_fetch_add(&Counter, 0, __ATOMIC_RELAXED);
  printf("Config=%d Table=%d,%d,%d,%d Count=%d Scale=%g Fixed=%d\n", Config,
         Table[0], Table[1], Table[2], Table[3], P.Count, P.Scale, Fixed);
  return Config * 1000000L + Table[p[0] & 3] * 10000L + P.Count * 100L +
         (long)P.Scale + Fixed;
}

// Every thread reads the same generated globals; Fixed keeps its 7.
// GEN-COUNT-6: {{^}}Config=14 Table=1,13,8,0 Count=9 Scale=7.1875 Fixed=7{{$}}
// GEN: {{^}}result[0] = 14010914{{$}}
// GEN-NEXT: {{^}}result[1] = 14010914{{$}}
// GEN-NEXT: {{^}}result[2] = 14080914{{$}}
// GEN-NEXT: {{^}}result[3] = 14010914{{$}}
// GEN-NEXT: {{^}}result[4] = 14010914{{$}}
// GEN-NEXT: {{^}}result[5] = 14000914{{$}}
// REP-COUNT-6: {{^}}Config=14 Table=1,13,8,0 Count=9 Scale=7.1875 Fixed=7{{$}}
// REP: {{^}}replay result[0] = 14010914{{$}}
// REP-NEXT: {{^}}replay result[1] = 14010914{{$}}
// REP-NEXT: {{^}}replay result[2] = 14080914{{$}}
// REP-NEXT: {{^}}replay result[3] = 14010914{{$}}
// REP-NEXT: {{^}}replay result[4] = 14010914{{$}}
// REP-NEXT: {{^}}replay result[5] = 14000914{{$}}
// NAMED: 1
// Seed 1 draws other values; replay repeats them.
// SEEDED: {{^}}Config=2 Table=5,5,9,11 Count=3 Scale=-8.25 Fixed=7{{$}}
// SEEDED: {{^}}result[0] = 2050299{{$}}
// SEEDED-REP: {{^}}Config=2 Table=5,5,9,11 Count=3 Scale=-8.25 Fixed=7{{$}}
// SEEDED-REP: {{^}}replay result[0] = 2050299{{$}}
