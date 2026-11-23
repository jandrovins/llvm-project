// One pull step of PageRank over a graph in compressed sparse row (CSR) form,
// as in Gunrock's PageRank: each GPU thread takes one vertex and adds the rank
// of each in-neighbour, from RowOffsets[Vertex] up to RowOffsets[Vertex + 1],
// divided by that neighbour's out-degree. Written from scratch for this test.
//
// RUN: %inputgen-gpu-build pagerank -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.generate --num-teams=2 --num-threads=4 --max-objects=6 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.replay --max-objects=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu generate --seed=0 %t.generate --inputgen-data %t.again --num-teams=2 --num-threads=4 --max-objects=6
// RUN: cmp %t.inputgen %t.again
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Each thread's result for seed 0, as generated and replayed. The values are
// what seed 0 gives, not derived by hand. Every thread shares the graph; vertex
// 1 has a neighbour of out-degree 0, so its rank is -inf, in every mode.
//
// GENERATE: {{^}}result[0] = 0.38392857142857145{{$}}
// GENERATE-NEXT: {{^}}result[1] = -inf{{$}}
// GENERATE-NEXT: {{^}}result[2] = -1.7887276785714288{{$}}
// GENERATE-NEXT: {{^}}result[3] = 2.0186941964285716{{$}}
// GENERATE-NEXT: {{^}}result[4] = 2.4380580357142856{{$}}
// GENERATE-NEXT: {{^}}result[5] = -1.7887276785714288{{$}}
// GENERATE-NEXT: {{^}}result[6] = 0.38392857142857145{{$}}
// GENERATE-NEXT: {{^}}result[7] = 0{{$}}
//
// REPLAY: {{^}}replay result[0] = 0.38392857142857145{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = -inf{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = -1.7887276785714288{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 2.0186941964285716{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = 2.4380580357142856{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = -1.7887276785714288{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = 0.38392857142857145{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = 0{{$}}

#include "gpu-thread-id.h"

#define THREADS_PER_TEAM 4

// The entry function: writes this thread's vertex's new rank to NewRank and
// returns it.
double pagerank(const int *RowOffsets, const int *Neighbours,
                const double *Rank, const int *OutDegree, double *NewRank,
                int Vertices, double Damping) {
  long Vertex = GPU_TEAM_ID() * THREADS_PER_TEAM + GPU_THREAD_ID();
  if (Vertex >= Vertices)
    return 0;
  double Sum = 0;
  for (int Edge = RowOffsets[Vertex]; Edge < RowOffsets[Vertex + 1]; ++Edge) {
    int Neighbour = Neighbours[Edge];
    Sum += Rank[Neighbour] / OutDegree[Neighbour];
  }
  double Result = (1 - Damping) / Vertices + Damping * Sum;
  NewRank[Vertex] = Result;
  return Result;
}
