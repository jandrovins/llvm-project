// One lane overwrites an input byte with a memset spanning a wide range.
// The other lanes atomically update a distant word in the same object.
// Compare results and final object digests in all three modes.
// RUN: %inputgen-gpu-build update -O0 %s %t.o0
// RUN: %inputgen-gpu-build update -O2 %s %t.o2
// RUN: %inputgen-gpu generate %t.o0.generate --num-threads=64 --int-min=7 --int-max=7 --max-pool-bytes=65536 --inputgen-data=%t.o0.record > %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record > %t.o0.chk
// RUN: %inputgen-gpu generate %t.o2.generate --num-threads=64 --int-min=7 --int-max=7 --max-pool-bytes=65536 --inputgen-data=%t.o2.record > %t.o2.gen
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record > %t.o2.rep
// RUN: %inputgen-gpu replay-checked %t.o2.generate --inputgen-data=%t.o2.record > %t.o2.chk
// RUN: sh -ec 'for mode in o0 o2; do \
// RUN:   path="$1.$mode"; \
// RUN:   sed "/^serialized input = /d" "$path.gen" > "$path.results"; \
// RUN:   sed "s/^replay result/result/" "$path.rep" > "$path.native"; \
// RUN:   sed "s/^replay result/result/" "$path.chk" > "$path.checked"; \
// RUN:   cmp "$path.results" "$path.native"; \
// RUN:   cmp "$path.results" "$path.checked"; \
// RUN:   FileCheck "$2" < "$path.results"; \
// RUN: done' check-results %t %s
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// CHECK: {{^}}result[0] = 178{{$}}
// CHECK-COUNT-63: {{^}}result[{{[0-9]+}}] = 1{{$}}
// CHECK: {{^}}object args+0 {{.*}}{{$}}

#include "../apps/gpu-thread-id.h"

int update(unsigned char *Data) {
  if (GPU_THREAD_ID() == 0) {
    volatile unsigned char *View = Data;
    unsigned Before = View[1015];
    __builtin_memset(Data + 1008, 57, 64);
    return Before + View[1008] + View[1024] + View[1071];
  }
  __atomic_fetch_add((unsigned *)(Data + 2048), 1, __ATOMIC_RELAXED);
  return 1;
}
