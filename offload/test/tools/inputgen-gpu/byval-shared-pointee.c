// A struct passed by value is one object every thread of the launch shares,
// and each thread gets a private copy of it: thread 0 writes through the
// struct's pointer, and after a barrier all 64 threads, in two warps, read
// what it wrote, while each thread's write to its copy's scalar stays its own.
// The struct's bool reads 0 or 1 even when the integer range holds neither,
// as does each bool of an array read only through a variable index.
// All three modes of one record agree, at -O0 and -O2.
// RUN: %inputgen-gpu-build share -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=9 %t.o0.generate --num-threads=64 --inputgen-data=%t.o0.record | FileCheck %s
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s
// RUN: %inputgen-gpu-build share -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=9 %t.o2.generate --num-threads=64 --inputgen-data=%t.o2.record | FileCheck %s
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// 42000 for what thread 0 wrote, 100 for the private scalar, 10 times a bool
// of the array and the bool.
// CHECK-COUNT-64: {{^(replay )?}}result[{{[0-9]+}}] = 421{{[01]}}{{[01]}}{{$}}

#include "apps/gpu-thread-id.h"

struct S {
  _Bool Flag;
  int Count;
  int *Data;
  _Bool Flags[4];
};

int share(struct S Value) {
  long T = GPU_THREAD_ID();
  if (T == 0)
    Value.Data[0] = 42;
  Value.Count = (int)T * 10;
  GPU_TEAM_BARRIER();
  int Seen = Value.Data[0];
  GPU_TEAM_BARRIER();
  return Seen * 1000 + (Value.Count == T * 10 ? 100 : 0) +
         10 * Value.Flags[T % 4] + Value.Flag;
}
