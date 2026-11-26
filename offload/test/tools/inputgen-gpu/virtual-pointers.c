// In the generate image, in generate and in checked replay, a pointer into an
// InputGen object is a token: tag 01, the object's launch-wide id, check bits
// 101 and the offset biased by 2^32. Object 0 holds the arguments; each
// pointer argument's object, and the object a loaded pointer names, come in
// the order they are first read: ids 1, 2, 3 and 4, which thread 1 shares
// with thread 0, as every object of the launch. A local and a global keep
// their real addresses, below 2^62.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build virtual_pointers -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 --num-threads=2 --max-objects=5 %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu-build virtual_pointers -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 --num-threads=2 --max-objects=5 %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REPLAY
// Ids of P, G and the loaded pointer, then the flags: every token's fields,
// and the local and the global below 2^62.
// GEN: {{^}}result[0] = 1020411{{$}}
// GEN-NEXT: {{^}}result[1] = 1020411{{$}}
// REPLAY: {{^}}replay result[0] = 1020411{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 1020411{{$}}

typedef __attribute__((address_space(1))) int GlobalInt;

static int Global;

// Whether Bits is a token at offset 0, and its id.
static int token(unsigned long Bits, unsigned long *Id) {
  *Id = Bits >> 36 & ((1ul << 26) - 1);
  return Bits >> 62 == 1 && (Bits >> 33 & 7) == 5 &&
         (Bits & ((1ul << 33) - 1)) == (1ul << 32);
}

long virtual_pointers(int *P, GlobalInt *G, int **Field) {
  volatile int Local = 0;
  unsigned long IdP, IdG, IdQ;
  int *Q = *Field;
  int Tokens = token((unsigned long)P, &IdP) & token((unsigned long)G, &IdG) &
               token((unsigned long)Q, &IdQ);
  // The addresses go through volatile integers: at -O2 AMDGPU's InstCombine
  // otherwise turns the test of the local's generic address into a compare in
  // private memory against 2^62 cast there, whose low 32 bits are 0, so it is
  // always false, in a program built without InputGen too.
  volatile unsigned long LocalBits = (unsigned long)&Local;
  volatile unsigned long GlobalBits = (unsigned long)&Global;
  int Real = LocalBits >> 62 == 0 && GlobalBits >> 62 == 0;
  return (long)IdP * 1000000 + (long)IdG * 10000 + (long)IdQ * 100 +
         Tokens * 10 + Real;
}
