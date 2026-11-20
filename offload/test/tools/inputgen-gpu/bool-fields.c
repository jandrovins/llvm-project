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
// Two adjacent bools copied as one 16-bit integer: each byte is drawn as 0 or
// 1, even with the integer range fixed at 12.
// RUN: %inputgen-gpu-build pair_flags -O2 %s %t.pair
// RUN: %inputgen-gpu generate %t.pair.generate --int-min=12 --int-max=12 --inputgen-data=%t.pair.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.pair.replay --inputgen-data=%t.pair.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.pair.generate --inputgen-data=%t.pair.record | FileCheck %s --check-prefix=REPLAY
// A bool's byte read first as an unsigned char takes any value, here 12; the
// bool read after it in a helper, whose load clang types as a bool from -O1
// on, is then not one the program may hold, error 5. (At -O0 clang's bool read
// has no type and is not checked, since a char tested against zero looks the
// same; and an inlined bool read reuses the char's byte.)
// RUN: %inputgen-gpu-build char_first -O2 %s %t.charfirst
// RUN: %not %inputgen-gpu generate %t.charfirst.generate --int-min=12 --int-max=12 --inputgen-data=%t.charfirst.record 2>&1 | FileCheck %s --check-prefix=TYPE
// TYPE: device GPU thread 0 reported InputGen factory error 5
// A byte the kernel writes and then tests against zero, at -O0 read like a C
// bool, keeps the value written: the 0-or-1 draw is not a check.
// RUN: %inputgen-gpu-build written_mask -O0 %s %t.mask
// RUN: %inputgen-gpu generate %t.mask.generate --seed=0 --inputgen-data=%t.mask.record | FileCheck %s --check-prefix=MASK
// RUN: %inputgen-gpu replay %t.mask.replay --inputgen-data=%t.mask.record | FileCheck %s --check-prefix=MASK
// RUN: %inputgen-gpu replay-checked %t.mask.generate --inputgen-data=%t.mask.record | FileCheck %s --check-prefix=MASK
// MASK: result[0] = 57{{$}}
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// Every digit is a bool's 0 or 1, or a sum of two (pair_flags' first digit);
// the last two are the recorded bytes.
// GEN: {{^}}result[0] = {{[0-2]?[01]?[01]?[01]?[01]?[01]}}{{$}}
// REPLAY: {{^}}replay result[0] = {{[0-2]?[01]?[01]?[01]?[01]?[01]}}{{$}}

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

struct Pair {
  _Bool A, B;
};

__attribute__((noinline)) static int sum(const struct Pair *P) {
  return P->A + P->B;
}

// The flags, then the record's bytes.
int pair_flags(struct Pair *P) {
  struct Pair Copy = *P;
  return sum(&Copy) * 100 + *(volatile unsigned char *)&P->A * 10 +
         *(volatile unsigned char *)&P->B;
}

__attribute__((noinline)) static int ready(const struct Flags *F) {
  return F->Ready;
}

int char_first(struct Flags *P) {
  int Byte = *(volatile unsigned char *)&P->Ready;
  return Byte + ready(P);
}

int written_mask(unsigned char *Mask) {
  Mask[0] = 5;
  Mask[1] = 7;
  return Mask[0] ? Mask[0] * 10 + Mask[1] : 0;
}
