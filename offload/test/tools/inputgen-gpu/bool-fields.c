// A C bool read from input is generated as 0 or 1, the only values a program
// may hold in one: read directly (at -O2 clang marks the load !range [0,2), so
// any other byte would be poison; at -O0 it compares the byte with zero),
// compared with 1, and after the struct is copied. The byte itself, read last
// as an unsigned char, shows what the record holds; checked and native replay
// give the same result.
// RUN: %inputgen-gpu-build read_flags -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --seed=0 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu-build read_flags -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --seed=0 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu generate %t.o2.generate --seed=1 | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu generate %t.o2.generate --seed=2 | FileCheck %s --check-prefix=GEN
// A struct copied from input is a typed copy from -O1 on (clang's -O0 copy has
// no field types and is rejected).
// RUN: %inputgen-gpu-build copy_flags -O2 %s %t.copy
// RUN: %inputgen-gpu generate %t.copy.generate --seed=0 --inputgen-data=%t.copy.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.copy.replay --inputgen-data=%t.copy.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.copy.generate --inputgen-data=%t.copy.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu generate %t.copy.generate --seed=1 | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu generate %t.copy.generate --seed=2 | FileCheck %s --check-prefix=GEN
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// Every digit is a bool's 0 or 1, the last two the recorded bytes.
// GEN: {{^}}result[0] = {{[01]?[01]?[01]?[01]?[01]?[01]}}{{$}}
// REPLAY: {{^}}replay result[0] = {{[01]?[01]?[01]?[01]?[01]?[01]}}{{$}}

struct Flags {
  _Bool Ready;
  int Count;
  _Bool Done;
  char Pad[20];
};

__attribute__((noinline)) static int done(const struct Flags *F) {
  return F->Done;
}

// The bytes, read last as unsigned chars, are what the record holds.
static int bytes(struct Flags *P) {
  return *(volatile unsigned char *)&P->Ready * 10 +
         *(volatile unsigned char *)&P->Done;
}

int read_flags(struct Flags *P) {
  int Ready = P->Ready;
  int IsOne = P->Done == 1;
  return Ready * 1000 + IsOne * 100 + bytes(P);
}

int copy_flags(struct Flags *P) {
  struct Flags Copy = *P;
  int Copied = done(&Copy);
  return Copied * 1000 + Copy.Ready * 100 + bytes(P);
}
