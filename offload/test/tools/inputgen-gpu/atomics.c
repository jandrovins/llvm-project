// Atomic read-modify-writes of input memory. With every generated integer 7,
// `atomics` returns two decimal digits per value, in this order:
//   07  the add's old value, generated input;
//   10  the field after adding 3;
//   01  a compare-exchange expecting 7 succeeds,
//   20  and writes 20;
//   00  a compare-exchange expecting 99 fails,
//   07  reports the generated 7,
//   07  and leaves the field alone;
//   04  an add of a field written before reads the written 4, not input,
//   05  and leaves 5.
// Replay repeats it, at -O0 and -O2. Another seed and the default range give
// values replay must repeat exactly. A companion entry doing one more atomic on
// a field past every byte the recording decided is error 3 when replaying that
// record, whose object holds only the 16 bytes it decided.
//
// RUN: %inputgen-gpu-build atomics -O2 %s %t
// RUN: %inputgen-gpu generate %t.generate --int-min=7 --int-max=7 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build atomics -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --int-min=7 --int-max=7 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate %t.generate --seed=5 --num-threads=4 --inputgen-data=%t.seeded > %t.seeded.generate
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.seeded > %t.seeded.replay
// RUN: sed -e '/^serialized input = /d' %t.seeded.generate > %t.seeded.generate.results
// RUN: sed -e 's/^replay //' %t.seeded.replay > %t.seeded.replay.results
// RUN: cmp %t.seeded.generate.results %t.seeded.replay.results
//
// RUN: %inputgen-gpu-build atomics_more -O2 %s %t.more
// RUN: %not %inputgen-gpu replay-checked %t.more.generate --inputgen-data=%t.record 2>&1 | FileCheck %s --check-prefix=UNRECORDED
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GEN: {{^}}result[0] = 71001200007070405{{$}}
// REP: {{^}}replay result[0] = 71001200007070405{{$}}
// UNRECORDED: device GPU thread 0 reported InputGen factory error 3

long atomics(int *P) {
  int Old = __atomic_fetch_add(&P[0], 3, __ATOMIC_RELAXED);
  int Expected = 7;
  int Swapped = __atomic_compare_exchange_n(&P[1], &Expected, 20, 0,
                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  int Unexpected = 99;
  int Failed = __atomic_compare_exchange_n(&P[2], &Unexpected, 30, 0,
                                           __ATOMIC_RELAXED, __ATOMIC_RELAXED);
  P[3] = 4;
  int Written = __atomic_fetch_add(&P[3], 1, __ATOMIC_RELAXED);
  int Values[9] = {Old,        P[0], Swapped, P[1], Failed,
                   Unexpected, P[2], Written, P[3]};
  long Result = 0;
  for (int I = 0; I < 9; ++I)
    Result = Result * 100 + Values[I];
  return Result;
}

long atomics_more(int *P) {
  long Result = atomics(P);
  return Result + __atomic_fetch_add(&P[4], 1, __ATOMIC_RELAXED);
}
