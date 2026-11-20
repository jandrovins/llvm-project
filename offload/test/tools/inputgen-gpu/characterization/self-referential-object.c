// Hold an interior pointer locally, in its own object, and in a second
// object. Touch a fresh pointer field after storing the aliases. Writes
// through each alias must then be visible through the others in both replays.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// RUN: %inputgen-gpu-build aliases -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o0.generate | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay %t.o0.replay | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu-build aliases -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay-checked %t.o2.generate | FileCheck %s --check-prefix=REP
// RUN: %inputgen-gpu replay %t.o2.replay | FileCheck %s --check-prefix=REP
// GEN: {{^}}result[0] = 233141{{$}}
// REP: {{^}}replay result[0] = 233141{{$}}

struct Node {
  volatile int *volatile Link;
  volatile int *volatile Child;
  volatile int Values[128];
};

int aliases(struct Node *A, struct Node *B) {
  volatile int *Local = &A->Values[127];
  A->Link = Local;
  B->Link = Local;
  volatile int *Child = B->Child;
  *Child = 41;
  *A->Link = 23;
  int First = *B->Link;
  *B->Link = 31;
  return 10000 * First + 100 * *Local + *Child;
}
