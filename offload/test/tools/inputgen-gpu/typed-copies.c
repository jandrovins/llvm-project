// Struct copies at -O1 and -O2, which clang describes field by field, copy
// each field with its type, in generate and replay: scalar fields keep their
// generated values, and a pointer field copied from an unread source names the
// source's object, so a store through the copy is seen through the source.
// RUN: %inputgen-gpu-build typed_copies -O1 %s %t.o1
// RUN: %inputgen-gpu generate --seed=0 %t.o1.generate --objects-per-thread=12 --inputgen-data=%t.o1.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o1.generate --inputgen-data=%t.o1.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate --seed=0 %t.o1.generate --objects-per-thread=12 --inputgen-data=%t.o1.again
// RUN: cmp %t.o1.record %t.o1.again
// RUN: %inputgen-gpu-build typed_copies -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --objects-per-thread=12 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 7{{$}}
// REP: {{^}}replay result[0] = 7{{$}}

struct Node {
  struct Node *Next;
  int Value;
  float Weight;
};

struct Sample {
  double X;
  int Id;
  short Count;
  char Tag;
};

long typed_copies(struct Sample *DS, struct Sample *SS, struct Node *DN,
                  struct Node *SN, struct Node *Array, struct Node *Source) {
  long Seen = 0;
  // A struct of scalars.
  *DS = *SS;
  volatile struct Sample *VD = DS, *VS = SS;
  Seen |= (long)(VD->X == VS->X && VD->Id == VS->Id && VD->Count == VS->Count &&
                 VD->Tag == VS->Tag)
          << 0;
  // A struct with a pointer, then a store through the copied pointer.
  *DN = *SN;
  DN->Next->Value = 42;
  volatile struct Node *VN = SN;
  Seen |= (long)(VN->Next->Value == 42 && VN->Value == DN->Value) << 1;
  // An array of structs, copied element by element.
  for (int I = 0; I < 2; ++I)
    Array[I] = Source[I];
  Array[1].Next->Value = 7;
  volatile struct Node *VSource = Source;
  Seen |= (long)(VSource[1].Next->Value == 7) << 2;
  return Seen;
}
