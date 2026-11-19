// An entry function that takes a struct by value. Its copy would be made in
// the call's lowering, with no callback, so in the generate image the function
// reads and writes the generated object itself, through callbacks; the replay
// image keeps the by-value copy of the recorded bytes. The struct holds a bool,
// an int and a pointer; the function writes through the pointer and to its
// copy. All three modes agree, at -O0 and -O2.
// RUN: %inputgen-gpu-build byval_entry -O0 %s %t.o0
// RUN: %inputgen-gpu generate %t.o0.generate --int-min=1 --int-max=1 --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu-build byval_entry -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o2.generate --int-min=1 --int-max=1 --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=GEN
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REPLAY
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record | FileCheck %s --check-prefix=REPLAY
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher, inputgen-gpu-nvptx-image
// Count and Flag are 1, Data[0] is written as 4, and the copy's Count as 0:
// 1 + 100 + 4 + 0.
// GEN: {{^}}result[0] = 105{{$}}
// REPLAY: {{^}}replay result[0] = 105{{$}}

struct S {
  _Bool Flag;
  int Count;
  int *Data;
};

int byval_entry(struct S Value) {
  Value.Data[0] = 4;
  int Sum = Value.Count;
  if (Value.Flag)
    Sum += 100;
  Value.Count = 0;
  return Sum + Value.Data[0] + Value.Count;
}
