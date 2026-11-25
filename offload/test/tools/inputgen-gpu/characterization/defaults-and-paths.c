// Default capacities have observable boundaries: the last int of a 1024-byte
// target fits, and the one after it makes generation run again with larger
// objects. --max-objects bounds the objects of the launch, arguments included.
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
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=1 --num-threads=1 --object-bytes=1024 --max-objects=4 --inputgen-data=%t.explicit > %t.out
// RUN: FileCheck %s --check-prefix=EXPLICIT < %t.out
// RUN: cmp %t.dir.with.dot/program.inputgen %t.explicit
// RUN: not test -e %t.inputgen
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.explicit --num-teams=2 --num-threads=3 --object-bytes=7 --max-objects=0 | FileCheck %s --check-prefix=REPLAY
// RUN: %not %inputgen-gpu replay-checked %t.missing.image --inputgen-data=%t.explicit --object-bytes=7 --max-objects=0 > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=IMAGE --implicit-check-not='{{.}}' < %t.out
//
// A record write failure precedes result reporting. A successful launch alone
// is not success when the destination cannot be opened.
// RUN: %not %inputgen-gpu generate --seed=0 %t.generate --inputgen-data=%t.dir.with.dot/missing-dir/record > %t.out 2>&1
// RUN: FileCheck %s --check-prefix=WRITE --implicit-check-not='{{.}}' < %t.out
//
// One fewer object fails; a fourth target fails with --max-objects=4, and
// fits with the default. An int beyond 1024 bytes makes generation run again
// with objects of 2048 bytes.
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate --seed=0 %t.generate --max-objects=3 --inputgen-data=%t.no-slots 2>&1 | FileCheck %s --check-prefix=CAPACITY
// RUN: not test -e %t.no-slots
// RUN: sh -c '"$@"; test "$?" -eq 1' check-exit %inputgen-gpu generate --seed=0 %t.many.generate --max-objects=4 --inputgen-data=%t.no-many 2>&1 | FileCheck %s --check-prefix=CAPACITY
// RUN: not test -e %t.no-many
// RUN: %inputgen-gpu generate --seed=0 %t.many.generate --inputgen-data=%t.many.record | FileCheck %s --check-prefix=FOUR
// RUN: %inputgen-gpu generate --seed=0 %t.far.generate --inputgen-data=%t.grown-far 2>&1 | FileCheck %s --check-prefixes=RETRY,ONE
// RUN: test -e %t.grown-far
// RUN: %inputgen-gpu generate --seed=0 %t.far.generate --object-bytes=1040 --inputgen-data=%t.far.record | FileCheck %s --check-prefix=ONE
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// With seed 0, fits() gives 19, too_many() 33 and too_far() 12; the values are
// what seed 0 gives, not derived by hand.
// NOEXT: serialized input = {{.*}}.dir.with.dot/program.inputgen{{$}}
// NOEXT-NEXT: result[0] = 19{{$}}
// NOEXT-NOT: result
// MULTI: serialized input = {{.*}}.dir.with.dot/program.part.inputgen{{$}}
// MULTI-NEXT: result[0] = 19{{$}}
// MULTI-NOT: result
// EXPLICIT: serialized input = {{.*}}.explicit{{$}}
// EXPLICIT-NEXT: result[0] = 19{{$}}
// EXPLICIT-NOT: result
// REPLAY: {{^}}replay result[0] = 19{{$}}
// REPLAY-NOT: result
// IMAGE: {{^}}llvm-inputgen-gpu: error: failed to read image file '{{.*}}.missing.image'{{$}}
// WRITE: {{^}}llvm-inputgen-gpu: error: failed to open generated data file '{{.*}}/missing-dir/record'{{$}}
// CAPACITY: device GPU thread 0 reported InputGen factory error 2
// FOUR: result[0] = 33{{$}}
// RETRY: llvm-inputgen-gpu: an access needs objects of 1028 bytes; generating again with objects of 32768000 bytes in a pool of 524288000 bytes
// ONE: result[0] = 12{{$}}

int fits(int *A, int *B, int *C) { return A[255] + B[0] + C[0]; }
int too_many(int *A, int *B, int *C, int *D) {
  return A[0] + B[0] + C[0] + D[0];
}
int too_far(int *A) { return A[256]; }
