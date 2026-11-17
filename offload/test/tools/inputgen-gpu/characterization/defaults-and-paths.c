// Default capacities have observable boundaries: three pointer targets fit in
// addition to the arguments; the last int of a 1024-byte target fits too.
// RUN: %inputgen-gpu-build fits -O0 %s %t
// RUN: %inputgen-gpu-build too_many -O0 %s %t.many
// RUN: %inputgen-gpu-build too_far -O0 %s %t.far
// RUN: rm -rf %t.dir.with.dot
// RUN: mkdir -p %t.dir.with.dot
//
// An extensionless image in a dotted directory gets a .inputgen suffix.
// RUN: cp %t.generate %t.dir.with.dot/program
// RUN: %inputgen-gpu generate --seed=0 %t.dir.with.dot/program > %t.out
// RUN: FileCheck %s --check-prefix=NOEXT < %t.out
// RUN: test -s %t.dir.with.dot/program.inputgen
// RUN: %inputgen-gpu replay-checked %t.dir.with.dot/program | FileCheck %s --check-prefix=REPLAY
//
// Only the last extension is replaced. Default and explicit capacities produce
// exactly the same record, including geometry and capacity metadata.
// RUN: cp %t.generate %t.dir.with.dot/program.part.image
// RUN: %inputgen-gpu generate --seed=0 %t.dir.with.dot/program.part.image --num-teams=0 --num-threads=0 > %t.out
// RUN: FileCheck %s --check-prefix=MULTI < %t.out
// RUN: cmp %t.dir.with.dot/program.inputgen %t.dir.with.dot/program.part.inputgen
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=1 --num-threads=1 --object-bytes=1024 --objects-per-thread=4 --inputgen-data=%t.explicit > %t.out
// RUN: FileCheck %s --check-prefix=EXPLICIT < %t.out
// RUN: cmp %t.dir.with.dot/program.inputgen %t.explicit
// RUN: not test -e %t.inputgen
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.explicit --num-teams=2 --num-threads=3 --object-bytes=7 --objects-per-thread=0 | FileCheck %s --check-prefix=REPLAY
// RUN: %not %inputgen-gpu replay-checked %t.missing.image --inputgen-data=%t.explicit --object-bytes=7 --objects-per-thread=0 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=IMAGE --implicit-check-not='{{.}}' < %t.out
//
// A record write failure precedes result reporting. A successful launch alone
// is not success when the destination cannot be opened.
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data=%t.dir.with.dot/missing-dir/record > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=WRITE --implicit-check-not='{{.}}' < %t.out
//
// One fewer slot fails; a fourth target or an int beyond 1024 bytes fails with
// defaults. Increasing the corresponding option makes the same image succeed.
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate --seed=0 %t.generate --objects-per-thread=3 --inputgen-data=%t.no-slots 2>&1 | FileCheck %s --check-prefix=CAPACITY
// RUN: not test -e %t.no-slots
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate --seed=0 %t.many.generate --inputgen-data=%t.no-many 2>&1 | FileCheck %s --check-prefix=CAPACITY
// RUN: not test -e %t.no-many
// RUN: %inputgen-gpu generate --seed=0 %t.many.generate --objects-per-thread=5 --inputgen-data=%t.many.record | FileCheck %s --check-prefix=FOUR
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate --seed=0 %t.far.generate --inputgen-data=%t.no-far 2>&1 | FileCheck %s --check-prefix=BOUNDS
// RUN: not test -e %t.no-far
// RUN: %inputgen-gpu generate --seed=0 %t.far.generate --object-bytes=1032 --inputgen-data=%t.far.record | FileCheck %s --check-prefix=ONE
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// With seed 0: fits() reads 0 + 15 + 0, too_many() 12 + 15 + 0 + 7, and
// too_far() 12.
// NOEXT: serialized input = {{.*}}.dir.with.dot/program.inputgen{{$}}
// NOEXT-NEXT: result[0] = 15{{$}}
// NOEXT-NOT: {{.}}
// MULTI: serialized input = {{.*}}.dir.with.dot/program.part.inputgen{{$}}
// MULTI-NEXT: result[0] = 15{{$}}
// MULTI-NOT: {{.}}
// EXPLICIT: serialized input = {{.*}}.explicit{{$}}
// EXPLICIT-NEXT: result[0] = 15{{$}}
// EXPLICIT-NOT: {{.}}
// REPLAY: {{^}}replay result[0] = 15{{$}}
// REPLAY-NOT: {{.}}
// IMAGE: {{^}}llvm-inputgen-gpu: error: failed to read image file '{{.*}}.missing.image'{{$}}
// WRITE: {{^}}llvm-inputgen-gpu: error: failed to open generated data file '{{.*}}/missing-dir/record'{{$}}
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
// BOUNDS: device GPU thread 0 reported InputGen factory error 3
// FOUR: result[0] = 34{{$}}
// ONE: result[0] = 12{{$}}

int fits(int *A, int *B, int *C) { return A[255] + B[0] + C[0]; }
int too_many(int *A, int *B, int *C, int *D) {
  return A[0] + B[0] + C[0] + D[0];
}
int too_far(int *A) { return A[256]; }
