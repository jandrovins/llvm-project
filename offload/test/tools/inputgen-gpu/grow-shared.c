// Objects grow in the launch while many threads use them, with no second run
// and one launch of __ig_entry:
//  - every thread of two teams writes its own element of Shared past its
//    first 1024 bytes, so they grow it at once, and reads its neighbour's
//    after the team's barrier;
//  - every lane of the first warp grows its own object, which Own's field for
//    it points to, past its first 1024 bytes at once;
//  - thread 0 fills Filled across its first piece's end, then reads a byte of
//    the fill in the new piece, and one past it that the run never wrote.
// Results and object digests agree in all three modes, at -O0 and -O2; each
// digest covers its object's recorded capacity, not the grown pieces' unused
// tail, which the replays do not have.
// RUN: %inputgen-gpu-build grow -O0 %s %t.o0
// RUN: %inputgen-gpu-build grow -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o0.generate --num-teams=2 --num-threads=64 --inputgen-data=%t.o0.record --time-kernels > %t.o0.gen 2> %t.o0.err
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.chk
// RUN: %inputgen-gpu generate %t.o2.generate --num-teams=2 --num-threads=64 --inputgen-data=%t.o2.record --time-kernels > %t.o2.gen 2> %t.o2.err
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.chk
// RUN: FileCheck %s --check-prefix=ONCE --implicit-check-not='generating again' < %t.o0.err
// RUN: FileCheck %s --check-prefix=ONCE --implicit-check-not='generating again' < %t.o2.err
// RUN: sh -ec 'for mode in o0 o2; do \
// RUN:   path="$1.$mode"; \
// RUN:   sed "/^serialized input = /d" "$path.gen" > "$path.results"; \
// RUN:   sed "s/^replay result/result/" "$path.rep" > "$path.native"; \
// RUN:   sed "s/^replay result/result/" "$path.chk" > "$path.checked"; \
// RUN:   cmp "$path.results" "$path.native"; \
// RUN:   cmp "$path.results" "$path.checked"; \
// RUN:   FileCheck "$2" < "$path.results"; \
// RUN: done' check-results %t %s
// RUN: cmp %t.o0.results %t.o2.results
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// ONCE-COUNT-1: llvm-inputgen-gpu: kernel '__ig_entry' of 'grow' took
// ONCE-NOT: kernel '__ig_entry'
// Thread I returns its neighbour's index, I ^ 1, plus 1000 times its lane for
// the first warp, plus 100 times the fill's byte, 7, for thread 0.
// CHECK: {{^}}result[0] = 701{{$}}
// CHECK-NEXT: {{^}}result[1] = 1000{{$}}
// CHECK-NEXT: {{^}}result[2] = 2003{{$}}
// CHECK: {{^}}result[127] = 126{{$}}
// CHECK: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK: {{^}}object args+8+248 = 0x{{[0-9a-f]+}}{{$}}

#include "apps/gpu-thread-id.h"

int grow(volatile int *Shared, int *volatile *Own, volatile char *Filled) {
  long I = GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID();
  Shared[256 + I] = (int)I;
  int Mine = 0;
  if (I < 32) {
    volatile int *Object = Own[I];
    Object[300] = (int)GPU_LANE_ID();
    Mine = 1000 * Object[300];
  }
  int Fill = 0;
  if (I == 0) {
    __builtin_memset((char *)Filled + 1000, 7, 100);
    Fill = 100 * Filled[1050] + 0 * Filled[1200];
  }
  GPU_TEAM_BARRIER();
  return Shared[256 + (I ^ 1)] + Mine + Fill;
}
