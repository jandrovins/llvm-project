// A function pointer read from input, or passed in as an argument, holds a
// generated value, so calling it would jump into data and fault the GPU. The
// pass rejects such programs when it builds them: both images get the warning
// and no entry kernel.
// RUN: %inputgen-gpu-build from_table -O2 %s %t.table 2>&1 | FileCheck %s --check-prefix=TABLE
// RUN: llvm-dis %t.table.generate.bc -o - | FileCheck %s --check-prefix=IR
// RUN: llvm-dis %t.table.replay.bc -o - | FileCheck %s --check-prefix=IR
// RUN: %inputgen-gpu-build from_argument -O0 %s %t.argument 2>&1 | FileCheck %s --check-prefix=ARGUMENT
// RUN: llvm-dis %t.argument.generate.bc -o - | FileCheck %s --check-prefix=IR
// RUN: llvm-dis %t.argument.replay.bc -o - | FileCheck %s --check-prefix=IR
// REQUIRES: inputgen-gpu-image
// TABLE-COUNT-2: warning: InputGen GPU does not support calling a function pointer that may come from input in 'from_table'
// ARGUMENT-COUNT-2: warning: InputGen GPU does not support calling a function pointer that may come from input in 'from_argument'
// IR-NOT: @__ig_entry
// IR-NOT: @__ig_replay_entry

typedef int (*Fn)(int);

int from_table(Fn *t) { return t[0](1); }

int from_argument(Fn g) { return g(1); }
