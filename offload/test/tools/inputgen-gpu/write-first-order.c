// A byte that one thread stores to before any thread reads it starts at 0, in
// the generate run and in the record, so a replay in which another thread
// reads it first reads 0, a value the generate run could have given, with no
// error 4. Two entry functions with the same argument: store_then_load
// (thread 0 stores 1, then, after a barrier, thread 1 loads) and
// load_then_store (the other order). The record of each replays with the
// other's code, natively and checked, and the word ends at 1 in every run.
// RUN: %inputgen-gpu-build store_then_load -O2 %s %t.sl
// RUN: %inputgen-gpu-build load_then_store -O2 %s %t.ls
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=5 %t.sl.generate --num-threads=2 --inputgen-data=%t.sl.record | FileCheck %s --check-prefix=STORED
// RUN: %inputgen-gpu replay-checked %t.ls.generate --inputgen-data=%t.sl.record | FileCheck %s --check-prefix=EARLY
// RUN: %inputgen-gpu replay %t.ls.replay --inputgen-data=%t.sl.record | FileCheck %s --check-prefix=EARLY
// RUN: %inputgen-gpu generate --seed=0 --int-min=5 --int-max=5 %t.ls.generate --num-threads=2 --inputgen-data=%t.ls.record | FileCheck %s --check-prefix=INPUT
// RUN: %inputgen-gpu replay-checked %t.sl.generate --inputgen-data=%t.ls.record | FileCheck %s --check-prefix=STORED
// RUN: %inputgen-gpu replay %t.sl.replay --inputgen-data=%t.ls.record | FileCheck %s --check-prefix=STORED
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// Thread 1's result is what it loaded; thread 0's the word's final value.
// STORED: {{^(replay )?}}result[0] = 1{{$}}
// STORED-NEXT: {{^(replay )?}}result[1] = 1{{$}}
// EARLY: {{^(replay )?}}result[0] = 1{{$}}
// EARLY-NEXT: {{^(replay )?}}result[1] = 0{{$}}
// INPUT: {{^}}result[0] = 1{{$}}
// INPUT-NEXT: {{^}}result[1] = 5{{$}}

#include "apps/gpu-thread-id.h"

int store_then_load(int *P) {
  int Loaded = 0;
  if (GPU_THREAD_ID() == 0)
    __atomic_store_n(P, 1, __ATOMIC_RELAXED);
  GPU_TEAM_BARRIER();
  if (GPU_THREAD_ID() == 1)
    Loaded = __atomic_load_n(P, __ATOMIC_RELAXED);
  GPU_TEAM_BARRIER();
  return GPU_THREAD_ID() ? Loaded : __atomic_load_n(P, __ATOMIC_RELAXED);
}

int load_then_store(int *P) {
  int Loaded = 0;
  if (GPU_THREAD_ID() == 1)
    Loaded = __atomic_load_n(P, __ATOMIC_RELAXED);
  GPU_TEAM_BARRIER();
  if (GPU_THREAD_ID() == 0)
    __atomic_store_n(P, 1, __ATOMIC_RELAXED);
  GPU_TEAM_BARRIER();
  return GPU_THREAD_ID() ? Loaded : __atomic_load_n(P, __ATOMIC_RELAXED);
}
