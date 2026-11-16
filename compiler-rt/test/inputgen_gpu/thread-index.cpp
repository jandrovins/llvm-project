// Check the mapping from hardware IDs to slices and the thread count of a
// geometry, against formulas written here independently of the helpers.
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-src %s -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <vector>

struct Geometry {
  uint32_t Teams[3];
  uint32_t Threads[3];
};

// Team-major, then Z, Y, X within each, so X varies fastest.
static uint64_t expectedIndex(const Geometry &G, const uint32_t Team[3],
                              const uint32_t Thread[3]) {
  uint64_t PerTeam = uint64_t(G.Threads[0]) * G.Threads[1] * G.Threads[2];
  uint64_t TeamIndex = Team[0] + uint64_t(G.Teams[0]) *
                                     (Team[1] + uint64_t(G.Teams[1]) * Team[2]);
  uint64_t ThreadIndex =
      Thread[0] +
      uint64_t(G.Threads[0]) * (Thread[1] + uint64_t(G.Threads[1]) * Thread[2]);
  return TeamIndex * PerTeam + ThreadIndex;
}

// Every ID of the geometry gets its expected, distinct index, every index
// below the thread count is reached, and one past an extent in any dimension
// gets no slice.
static void checkGeometry(const Geometry &G) {
  uint32_t Count = inputgenGPUThreadCount(G.Teams, G.Threads);
  assert(Count == uint64_t(G.Teams[0]) * G.Teams[1] * G.Teams[2] *
                      G.Threads[0] * G.Threads[1] * G.Threads[2]);
  std::vector<bool> Seen(Count);
  uint32_t Team[3], Thread[3];
  for (Team[2] = 0; Team[2] < G.Teams[2]; ++Team[2])
    for (Team[1] = 0; Team[1] < G.Teams[1]; ++Team[1])
      for (Team[0] = 0; Team[0] < G.Teams[0]; ++Team[0])
        for (Thread[2] = 0; Thread[2] < G.Threads[2]; ++Thread[2])
          for (Thread[1] = 0; Thread[1] < G.Threads[1]; ++Thread[1])
            for (Thread[0] = 0; Thread[0] < G.Threads[0]; ++Thread[0]) {
              uint64_t Index =
                  inputgenGPUThreadIndex(G.Teams, G.Threads, Team, Thread);
              assert(Index == expectedIndex(G, Team, Thread));
              assert(Index < Count && !Seen[Index]);
              Seen[Index] = true;
            }
  for (bool S : Seen)
    assert(S);
  for (int D = 0; D < 3; ++D) {
    uint32_t Zero[3] = {0, 0, 0}, Out[3] = {0, 0, 0};
    Out[D] = G.Teams[D];
    assert(inputgenGPUThreadIndex(G.Teams, G.Threads, Out, Zero) == UINT64_MAX);
    Out[D] = G.Threads[D];
    assert(inputgenGPUThreadIndex(G.Teams, G.Threads, Zero, Out) == UINT64_MAX);
  }
}

int main() {
  // One dimension is the mapping every earlier format used.
  Geometry Linear = {{3, 1, 1}, {4, 1, 1}};
  for (uint32_t Team = 0; Team < 3; ++Team)
    for (uint32_t Thread = 0; Thread < 4; ++Thread) {
      uint32_t TeamIds[3] = {Team, 0, 0}, ThreadIds[3] = {Thread, 0, 0};
      assert(inputgenGPUThreadIndex(Linear.Teams, Linear.Threads, TeamIds,
                                    ThreadIds) == Team * 4 + Thread);
    }
  checkGeometry(Linear);
  checkGeometry({{2, 3, 2}, {4, 2, 2}});
  checkGeometry({{1, 1, 5}, {1, 3, 1}});
  checkGeometry({{1, 1, 1}, {1, 1, 1}});

  // A zero extent, or a total above 32 bits, has no thread count.
  for (int D = 0; D < 6; ++D) {
    Geometry G = {{2, 2, 2}, {2, 2, 2}};
    (D < 3 ? G.Teams[D] : G.Threads[D - 3]) = 0;
    assert(inputgenGPUThreadCount(G.Teams, G.Threads) == 0);
  }
  Geometry Largest = {{65536, 1, 1}, {65535, 1, 1}};
  assert(inputgenGPUThreadCount(Largest.Teams, Largest.Threads) ==
         65536u * 65535u);
  Geometry TooLarge = {{65536, 1, 1}, {65536, 1, 1}};
  assert(inputgenGPUThreadCount(TooLarge.Teams, TooLarge.Threads) == 0);
  // Each extent fits, but the product of all six does not.
  Geometry Spread = {{256, 256, 256}, {256, 1, 1}};
  assert(inputgenGPUThreadCount(Spread.Teams, Spread.Threads) == 0);
  return 0;
}
