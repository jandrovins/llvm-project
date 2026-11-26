// Adjacent lanes first-touch overlapping unaligned words at the same load
// site. Some use bytes within the original extent, while others must grow
// the object. Both teams use the same object, and a second load site gives
// adjacent lanes disjoint words. All four bytes of each draw are 0x11, so
// every legal first-touch order gives the same result and record.
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
// DEFINE: %{launch} = timeout 120 %inputgen-gpu
// DEFINE: %{generate} = %{launch} generate --seed=37 --int-min=286331153 --int-max=286331153 --num-teams=2 --num-threads=64 --object-bytes=1024
//
// RUN: %inputgen-gpu-build overlap -O0 %s %t.o0
// RUN: %{generate} %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.gen 2> %t.o0.err
// RUN: not grep 'generating again' %t.o0.err
// RUN: %{generate} %t.o0.generate --inputgen-data=%t.o0.second > /dev/null
// RUN: %{generate} %t.o0.generate --inputgen-data=%t.o0.third > /dev/null
// RUN: cmp %t.o0.record %t.o0.second
// RUN: cmp %t.o0.record %t.o0.third
// RUN: %{launch} replay %t.o0.replay --inputgen-data=%t.o0.record > %t.o0.rep
// RUN: %{launch} replay-checked %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.chk
// RUN: FileCheck %s < %t.o0.gen
// RUN: FileCheck %s < %t.o0.rep
// RUN: FileCheck %s < %t.o0.chk
//
// RUN: %inputgen-gpu-build overlap -O2 %s %t.o2
// RUN: %{generate} %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.gen 2> %t.o2.err
// RUN: not grep 'generating again' %t.o2.err
// RUN: %{generate} %t.o2.generate --inputgen-data=%t.o2.second > /dev/null
// RUN: %{generate} %t.o2.generate --inputgen-data=%t.o2.third > /dev/null
// RUN: cmp %t.o2.record %t.o2.second
// RUN: cmp %t.o2.record %t.o2.third
// RUN: %{launch} replay %t.o2.replay --inputgen-data=%t.o2.record > %t.o2.rep
// RUN: %{launch} replay-checked %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.chk
// RUN: FileCheck %s < %t.o2.gen
// RUN: FileCheck %s < %t.o2.rep
// RUN: FileCheck %s < %t.o2.chk
//
// CHECK-COUNT-128: {{^(replay )?result\[[0-9]+\] = 1$}}
// CHECK-NOT: {{^(replay )?result\[}}

#include "../apps/gpu-thread-id.h"

typedef unsigned Word __attribute__((aligned(1), may_alias));

int overlap(const char *P) {
  long Lane = GPU_THREAD_ID();
  long Offset = 3 + 16 * (Lane / 2) + (Lane & 1) + ((Lane & 4) ? 1024 : 0);
  unsigned Overlapping = *(const volatile Word *)(P + Offset);
  unsigned Neighbour = *(const volatile unsigned *)(P + 512 + 4 * Lane);
  return Overlapping == 0x11111111u && Neighbour == 0x11111111u;
}
