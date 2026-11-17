// Integer accesses to pointer fields, in generate and replay, at -O0 and -O2.
// Each case sets one bit of the result. An integer store and a pointer load
// see the same bits, in either order; so do a pointer load and a later integer
// load. An integer load of an unread pointer field fixes it as a scalar input,
// so a later pointer load of it is error 5.
// RUN: %inputgen-gpu-build integer_pointer_fields -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build integer_pointer_fields -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
//
// At -O2 the copy of a struct holding one pointer is a 64-bit integer load and
// store tagged as a pointer; the load gives the field its object.
// RUN: %inputgen-gpu-build copied_pointer -O2 %s %t.copy
// RUN: %inputgen-gpu generate --seed=0 %t.copy.generate --inputgen-data=%t.copy.record | FileCheck %s --check-prefix=COPY
// RUN: %inputgen-gpu replay %t.copy.replay --inputgen-data=%t.copy.record | FileCheck %s --check-prefix=COPY-REP
//
// RUN: %inputgen-gpu-build integer_then_pointer_record -O0 %s %t.record
// RUN: %inputgen-gpu-build integer_then_pointer -O0 %s %t.type
// RUN: %inputgen-gpu generate --seed=0 %t.record.generate --inputgen-data=%t.type.record | FileCheck %s --check-prefix=RECORD
// RUN: %not %inputgen-gpu generate --seed=0 %t.type.generate --inputgen-data=%t.unused 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: %not %inputgen-gpu replay-checked %t.type.generate --inputgen-data=%t.type.record 2>&1 | FileCheck %s --check-prefix=TYPE
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 7{{$}}
// REP: {{^}}replay result[0] = 7{{$}}
// COPY: {{^}}result[0] = 3{{$}}
// COPY-REP: {{^}}replay result[0] = 3{{$}}
// RECORD: {{^}}result[0] = {{[0-9]+$}}
// TYPE: device GPU thread 0 reported InputGen factory error 5

// Volatile fields keep every access at -O2.
struct Node {
  struct Node *volatile Next;
  struct Node *volatile Alt;
  struct Node *volatile Other;
  volatile int Value;
};

static volatile long *bits(struct Node *volatile *Field) {
  return (volatile long *)Field;
}

long integer_pointer_fields(struct Node *N) {
  struct Node Local;
  Local.Value = 100;
  long Seen = 0;

  // An integer store, then a pointer load: the stored bits.
  *bits(&N->Next) = (long)&Local;
  Seen |= (long)(N->Next == &Local && N->Next->Value == 100) << 0;

  // A pointer store, then an integer load: the stored pointer's bits.
  N->Alt = &Local;
  Seen |= (long)(*bits(&N->Alt) == (long)&Local) << 1;

  // A pointer load, then an integer load: the address of the field's object.
  struct Node *First = N->Other;
  First->Value = 5;
  Seen |= (long)(*bits(&N->Other) == (long)First) << 2;
  return Seen;
}

struct One {
  struct Node *P;
};

int copied_pointer(struct One *D, struct One *S) {
  *D = *S;
  D->P->Value = 3;
  return S->P->Value;
}

// Records the field's integer input, which replay of integer_then_pointer
// reads before its pointer load.
long integer_then_pointer_record(struct Node *N) { return *bits(&N->Next); }

long integer_then_pointer(struct Node *N) {
  long Bits = *bits(&N->Next);
  return N->Next->Value + Bits;
}
