// One launch, one set of inputs: two teams of 128 threads get the same
// arguments and reach one object for each pointer. Every thread returns the
// shared scalar N; each writes its own element of a shared output and adds its
// input to a shared total, so the output and the total need both teams. The
// three modes of one record agree on the results and on every object's final
// bytes, at -O0 and -O2.
// RUN: %inputgen-gpu-build shared -O0 %s %t.o0
// RUN: %inputgen-gpu generate --seed=0 %t.o0.generate --num-teams=2 --num-threads=128 --inputgen-data=%t.o0.record > %t.o0.gen
// RUN: FileCheck %s < %t.o0.gen
// RUN: %inputgen-gpu replay %t.o0.replay --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.rep
// RUN: %inputgen-gpu replay-checked %t.o0.generate --inputgen-data=%t.o0.record | sed -e 's/^replay //' > %t.o0.chk
// RUN: grep -v '^serialized' %t.o0.gen > %t.o0.gen.lines
// RUN: cmp %t.o0.gen.lines %t.o0.rep
// RUN: cmp %t.o0.gen.lines %t.o0.chk
// RUN: %inputgen-gpu-build shared -O2 %s %t.o2
// RUN: %inputgen-gpu generate --seed=0 %t.o2.generate --num-teams=2 --num-threads=128 --inputgen-data=%t.o2.record | grep -v '^serialized' > %t.o2.gen
// RUN: %inputgen-gpu replay %t.o2.replay --inputgen-data=%t.o2.record | sed -e 's/^replay //' > %t.o2.rep
// RUN: cmp %t.o2.gen %t.o2.rep
// RUN: cmp %t.o0.gen.lines %t.o2.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK: {{^}}result[0] = [[N:[0-9]+]]{{$}}
// CHECK-COUNT-255: {{^}}result[{{[0-9]+}}] = [[N]]{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+8 = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+16 = 0x{{[0-9a-f]+}}{{$}}

#include "apps/gpu-thread-id.h"

int shared(const int *In, int *Out, int *Total, int N) {
  long I = GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID();
  Out[I] = In[I] + N;
  __atomic_fetch_add(Total, In[I], __ATOMIC_RELAXED);
  return N;
}
