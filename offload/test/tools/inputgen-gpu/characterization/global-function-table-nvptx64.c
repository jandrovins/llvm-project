// Function addresses supplied by the program remain callable. The table index
// and scalar argument come from input; the function address itself does not.
// RUN: %inputgen-gpu-build table_call -O2 %s %t
// RUN: llvm-dis %t.bc -o - | FileCheck %s --check-prefix=IR
// RUN: %inputgen-gpu generate %t.generate --seed=0 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.replay --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 30{{$}}
// REP: {{^}}replay result[0] = 30{{$}}
// IR: [[FN:%.*]] = load volatile ptr,
// IR: call i32 [[FN]](i32

typedef int (*Fn)(int);
static int twice(int x) { return 2 * x; }
static int thrice(int x) { return 3 * x; }
// Keep the indirect call at -O2 rather than folding the two function bodies
// into a select of arithmetic expressions.
static Fn volatile Table[2] = {twice, thrice};

int table_call(int *p) { return Table[p[0] & 1](p[1]); }
