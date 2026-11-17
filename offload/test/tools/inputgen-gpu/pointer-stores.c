// Pointer stores into objects: a field the program wrote holds the pointer it
// wrote, in generate and in replay, at -O0 and at -O2. Each case sets one bit
// of the result only if the program sees the pointer it stored, which the
// initial relation of the field cannot give.
// RUN: %inputgen-gpu-build pointer_stores -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --objects-per-thread=6 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --objects-per-thread=6 --inputgen-data=%t.o0.again
// RUN: cmp %t.o0.record %t.o0.again
// RUN: %inputgen-gpu-build pointer_stores -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --objects-per-thread=6 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REP
//
// A field only partly written has no pointer value: error 5 in generate, and
// in replay of a record from an entry with the same arguments.
// RUN: %inputgen-gpu-build half_written_record -O0 %s %t.record
// RUN: %inputgen-gpu-build half_written -O0 %s %t.half
// RUN: %inputgen-gpu generate --seed=0 %t.record.generate --inputgen-data=%t.half.record | FileCheck %s --check-prefix=RECORD
// RUN: %not %inputgen-gpu generate --seed=0 %t.half.generate --inputgen-data=%t.unused 2>&1 | FileCheck %s --check-prefix=TYPE
// RUN: %not %inputgen-gpu replay-checked %t.half.generate --inputgen-data=%t.half.record 2>&1 | FileCheck %s --check-prefix=TYPE
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// GEN: {{^}}result[0] = 31{{$}}
// REP: {{^}}replay result[0] = 31{{$}}
// RECORD: {{^}}result[0] = {{[0-9]+$}}
// TYPE: device GPU thread 0 reported InputGen factory error 5

// Volatile fields keep every access at -O2.
struct Node {
  struct Node *volatile Next;
  struct Node *volatile Alt;
  volatile int *volatile Interior;
  volatile int Value;
  volatile int Array[4];
};

long pointer_stores(struct Node *N, struct Node *M) {
  struct Node Local;
  Local.Value = 100;
  long Seen = 0;

  // A store, then a load: the stored pointer to a local.
  N->Next = &Local;
  Seen |= (long)(N->Next == &Local && N->Next->Value == 100) << 0;

  // A load, a store, a load: the second load gives the stored pointer, not
  // the field's first object again.
  struct Node *First = M->Next;
  First->Value = 7;
  M->Next = &Local;
  Seen |=
      (long)(M->Next == &Local && M->Next->Value == 100 && First->Value == 7)
      << 1;

  // Copying a pointer between fields: both name the same object.
  struct Node *Copied = M->Alt;
  Copied->Value = 5;
  N->Alt = M->Alt;
  Seen |= (long)(N->Alt == Copied && N->Alt->Value == 5) << 2;

  // An interior pointer.
  Copied->Array[2] = 9;
  N->Interior = &Copied->Array[2];
  Seen |= (long)(*N->Interior == 9 && N->Interior == &Copied->Array[2]) << 3;

  // A swap of two pointers.
  struct Node *Swapped = N->Alt;
  N->Alt = M->Next;
  M->Next = Swapped;
  Seen |= (long)(N->Alt->Value == 100 && M->Next->Value == 5) << 4;
  return Seen;
}

long half_written_record(struct Node *N) { return N->Value; }

long half_written(struct Node *N) {
  *(volatile int *)&N->Next = 7;
  return N->Next->Value;
}
