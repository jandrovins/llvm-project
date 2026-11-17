// Global (AS1) memory as input on the GPU. With every generated integer 7,
// `global_access` returns 1000 * Dev + 100 * Second + First + Third + Ldg:
//   Dev    = 1000, an AS1 global, used directly;
//   Second = 5, written through the AS1 argument before it is read, so not input;
//   First  = 7, read through the AS1 argument;
//   Third  = 7, read through an AS1 pointer field, which gets its own object;
//   Ldg    = 7, read with __ldg, which clang emits as an invariant AS1 load.
// So 1000521, in generate and replay. Another seed and the default range give
// values that replay must repeat exactly. Reading past an object through an
// AS1 pointer, into its mask, is error 3.
//
// RUN: %inputgen-gpu-build global_access -O2 %s %t
// RUN: %inputgen-gpu generate %t.generate --int-min=7 --int-max=7 --inputgen-data=%t.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.generate --inputgen-data=%t.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build global_access -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --int-min=7 --int-max=7 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate %t.generate --seed=3 --num-threads=4 --inputgen-data=%t.seeded > %t.seeded.generate
// RUN: %inputgen-gpu replay %t.generate --inputgen-data=%t.seeded > %t.seeded.replay
// RUN: sed -e '/^serialized input = /d' %t.seeded.generate > %t.seeded.generate.results
// RUN: sed -e 's/^replay //' %t.seeded.replay > %t.seeded.replay.results
// RUN: cmp %t.seeded.generate.results %t.seeded.replay.results
//
// RUN: %inputgen-gpu-build overrun -O2 %s %t.overrun
// RUN: %not %inputgen-gpu generate %t.overrun.generate --inputgen-data=%t.overrun.record 2>&1 | FileCheck %s --check-prefix=PAST-OBJECT
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// GEN: {{^}}result[0] = 1000521{{$}}
// REP: {{^}}replay result[0] = 1000521{{$}}
// PAST-OBJECT: device GPU thread 0 reported InputGen factory error 3

typedef __attribute__((address_space(1))) int GlobalInt;

struct Holder {
  GlobalInt *Data;
};

__attribute__((address_space(1))) int Dev = 1000;

int global_access(GlobalInt *A, struct Holder *H) {
  A[1] = 5;
  int First = A[0];
  int Second = A[1];
  int Third = H->Data[2];
  int Ldg = __nvvm_ldg_i((const int *)&A[3]);
  return 1000 * Dev + 100 * Second + First + Third + Ldg;
}

// With the default 1024-byte objects, element 256 is the first byte of the
// object's mask.
int overrun(GlobalInt *A) { return A[256]; }
