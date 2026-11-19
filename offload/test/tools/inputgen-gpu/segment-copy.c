// A struct with a shared-memory pointer field, copied from input by a helper:
// at -O2 clang copies the field as an integer, so the generate image's local
// copy holds the bits of the field's first value, a token, and the caller reads
// it back as a shared pointer. A segment pointer read from generic memory is
// checked once read, so generation stops with error 7 before the shared load.
// (Input never holds a shared pointer: such a program reads generated data as
// one. At -O0 clang's copy has no field types and is rejected at build time.)
// RUN: %inputgen-gpu-build entry -O2 %s %t.o2
// RUN: %not %inputgen-gpu generate %t.o2.generate --inputgen-data=%t.o2.record 2>&1 | FileCheck %s
// REQUIRES: nvptx64-nvidia-cuda, inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// CHECK: device GPU thread 0 reported InputGen factory error 7

typedef __attribute__((address_space(3))) int shared_int;
struct S {
  shared_int *P;
};

__attribute__((noinline)) void copy(struct S *Dst, const struct S *Src) {
  *Dst = *Src;
}

int entry(struct S *Src) {
  struct S Local;
  copy(&Local, Src);
  return *Local.P;
}
