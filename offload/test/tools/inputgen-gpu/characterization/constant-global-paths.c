// Constant global data and function tables stay program supplied. Exercise an
// interior address through helpers, plus local pointer fields. (It went to
// printf before virtual-pointers-simple, which does not support printf.)
// RUN: %inputgen-gpu-build constant_paths -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --num-teams=2 --num-threads=3 --objects-per-thread=1 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build constant_paths -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --num-teams=2 --num-threads=3 --objects-per-thread=1 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 91{{$}}
// GEN-NEXT: {{^}}result[1] = 91{{$}}
// GEN-NEXT: {{^}}result[2] = 91{{$}}
// GEN-NEXT: {{^}}result[3] = 91{{$}}
// GEN-NEXT: {{^}}result[4] = 91{{$}}
// GEN-NEXT: {{^}}result[5] = 91{{$}}
// GEN-NOT: result[6]
// REP: {{^}}replay result[0] = 91{{$}}
// REP-NEXT: {{^}}replay result[1] = 91{{$}}
// REP-NEXT: {{^}}replay result[2] = 91{{$}}
// REP-NEXT: {{^}}replay result[3] = 91{{$}}
// REP-NEXT: {{^}}replay result[4] = 91{{$}}
// REP-NEXT: {{^}}replay result[5] = 91{{$}}
// REP-NOT: result[6]

typedef int (*Fn)(int);
static int twice(int x) { return 2 * x; }
static int thrice(int x) { return 3 * x; }
static Fn const Table[2] = {twice, thrice};
static const int Values[] = {31, 47};
static const char Text[] = "!ok";

static __attribute__((noinline)) int ok(const char *s) {
  return s[0] == 'o' && s[1] == 'k';
}

static __attribute__((noinline)) int from_slot(const int *volatile *slot) {
  const int *p = *slot;
  return p ? *p : 0;
}

int constant_paths(void) {
  const int Local = 17;
  const int *volatile Slot = &Local;
  int Sum = from_slot(&Slot);
  Slot = 0;
  Sum += from_slot(&Slot);
  Slot = Values + 1;
  Sum += from_slot(&Slot);
  Fn A = *(Fn const volatile *)(Table + 0);
  Fn B = *(Fn const volatile *)(Table + 1);
  return Sum + A(4) + B(6) + ok(Text + 1);
}
