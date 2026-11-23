// A search of a binary search tree, a generic algorithm: two teams of 128
// threads walk one pointer-linked tree, which every thread shares, from its
// root, for the key of their thread id modulo 16, going left for a smaller
// key and right for a larger one, to a depth of 6. The tree's nodes are made
// as the threads first reach them, concurrently, and every value in them is
// drawn from the node's path from the arguments, so the results are pinned by
// the seed. Keys lie in [0, 15].
//
// Observables: each thread returns the depth at which it found its key, or -1;
// some find theirs; threads with the same key get the same result, having
// walked the same objects; the results are the same in the three modes of one
// record. Written from scratch for this test.
// RUN: %inputgen-gpu-build search -O0 %s %t.O0
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=15 --num-teams=2 --num-threads=128 %t.O0.generate --inputgen-data=%t.O0.record 2>/dev/null | grep -v '^serialized' > %t.O0.gen
// RUN: %inputgen-gpu replay %t.O0.replay --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.rep
// RUN: %inputgen-gpu replay-checked %t.O0.generate --inputgen-data=%t.O0.record | sed -e 's/^replay //' > %t.O0.chk
// RUN: %inputgen-gpu-build search -O2 %s %t.O2
// RUN: %inputgen-gpu generate --seed=0 --int-min=0 --int-max=15 --num-teams=2 --num-threads=128 %t.O2.generate --inputgen-data=%t.O2.record 2>/dev/null | grep -v '^serialized' > %t.O2.gen
// RUN: %inputgen-gpu replay %t.O2.replay --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.rep
// RUN: %inputgen-gpu replay-checked %t.O2.generate --inputgen-data=%t.O2.record | sed -e 's/^replay //' > %t.O2.chk
// RUN: cmp %t.O0.gen %t.O0.rep
// RUN: cmp %t.O0.gen %t.O0.chk
// RUN: cmp %t.O2.gen %t.O2.rep
// RUN: cmp %t.O2.gen %t.O2.chk
// RUN: grep -q '^result\[[0-9]*\] = [0-5]$' %t.O0.gen
// RUN: awk -F' = ' '/^result\[/{i = substr($1, 8) + 0; if ((i % 16) in R && R[i % 16] != $2) bad = 1; R[i % 16] = $2} END{exit bad}' %t.O0.gen
// RUN: awk -F' = ' '/^result\[/{i = substr($1, 8) + 0; if ((i % 16) in R && R[i % 16] != $2) bad = 1; R[i % 16] = $2} END{exit bad}' %t.O2.gen
// RUN: FileCheck %s < %t.O0.gen
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher
//
// CHECK-COUNT-256: {{^}}result[{{[0-9]+}}] = {{-1|[0-5]}}{{$}}
// CHECK-NEXT: {{^}}object args = 0x{{[0-9a-f]+}}{{$}}
// CHECK-NEXT: {{^}}object args+0 = 0x{{[0-9a-f]+}}{{$}}

#include "gpu-thread-id.h"

struct Node {
  int Key;
  struct Node *Left, *Right;
};

int search(const struct Node *Root) {
  int Key = (int)((GPU_TEAM_ID() * GPU_TEAM_SIZE() + GPU_THREAD_ID()) % 16);
  const struct Node *N = Root;
  for (int Depth = 0; N && Depth < 6; ++Depth) {
    int Here = N->Key;
    if (Here == Key)
      return Depth;
    N = Key < Here ? N->Left : N->Right;
  }
  return -1;
}
