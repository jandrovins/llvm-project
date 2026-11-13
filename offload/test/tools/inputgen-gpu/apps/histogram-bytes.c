// A 256-bin histogram of bytes, the histogram application of AMD's ROCm
// examples: each thread counts its items into its own column of a bin table in
// shared memory, then the threads of a team add up the columns, each taking
// some of the bins. Written from scratch for this test.
//
// RUN: %inputgen-gpu-build histogram -O0 %s %t
// RUN: %inputgen-gpu generate --seed=0 %t.image --num-teams=2 --num-threads=4 --object-bytes=2048 | FileCheck --check-prefix=GENERATE %s
// RUN: %inputgen-gpu replay %t.image --objects-per-thread=2 | FileCheck --check-prefix=REPLAY %s
// RUN: %inputgen-gpu generate --seed=0 %t.image --inputgen-data %t.again --num-teams=2 --num-threads=4 --object-bytes=2048
// RUN: cmp %t.inputgen %t.again
//
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

// Each thread's result for seed 0, as generated and replayed. The values are
// what seed 0 gives, not derived by hand.
//
// GENERATE: {{^}}result[0] = 3{{$}}
// GENERATE-NEXT: {{^}}result[1] = 4{{$}}
// GENERATE-NEXT: {{^}}result[2] = 4{{$}}
// GENERATE-NEXT: {{^}}result[3] = 4{{$}}
// GENERATE-NEXT: {{^}}result[4] = 7{{$}}
// GENERATE-NEXT: {{^}}result[5] = 6{{$}}
// GENERATE-NEXT: {{^}}result[6] = 3{{$}}
// GENERATE-NEXT: {{^}}result[7] = 1{{$}}
//
// REPLAY: {{^}}replay result[0] = 3{{$}}
// REPLAY-NEXT: {{^}}replay result[1] = 4{{$}}
// REPLAY-NEXT: {{^}}replay result[2] = 4{{$}}
// REPLAY-NEXT: {{^}}replay result[3] = 4{{$}}
// REPLAY-NEXT: {{^}}replay result[4] = 7{{$}}
// REPLAY-NEXT: {{^}}replay result[5] = 6{{$}}
// REPLAY-NEXT: {{^}}replay result[6] = 3{{$}}
// REPLAY-NEXT: {{^}}replay result[7] = 1{{$}}

#include "gpu-thread-id.h"

#define BINS 256
#define THREADS_PER_TEAM 4

static __attribute__((
    address_space(3),
    loader_uninitialized)) unsigned char ThreadBins[BINS * THREADS_PER_TEAM];

// The entry function: counts ItemsPerThread bytes of Data per thread into
// TeamBins, one row of BINS per team, and returns how many items the bins this
// thread adds up hold.
long histogram(const unsigned char *Data, unsigned *TeamBins,
               int ItemsPerThread) {
  long Team = GPU_TEAM_ID(), Thread = GPU_THREAD_ID();
  for (int Bin = 0; Bin < BINS; ++Bin)
    ThreadBins[Bin * THREADS_PER_TEAM + Thread] = 0;
  GPU_TEAM_BARRIER();
  for (int I = 0; I < ItemsPerThread; ++I) {
    unsigned Value =
        Data[(Team * THREADS_PER_TEAM + Thread) * ItemsPerThread + I];
    ++ThreadBins[Value * THREADS_PER_TEAM + Thread];
  }
  GPU_TEAM_BARRIER();
  long Counted = 0;
  for (int Bin = Thread; Bin < BINS; Bin += THREADS_PER_TEAM) {
    unsigned Total = 0;
    for (int J = 0; J < THREADS_PER_TEAM; ++J)
      Total += ThreadBins[Bin * THREADS_PER_TEAM + J];
    TeamBins[Team * BINS + Bin] = Total;
    Counted += Total;
  }
  return Counted;
}
