// Lanes of a warp or wavefront that find their bytes decided take no turn, and
// the others take one each, whatever the mix. A simulated lane reads its own
// four bytes across two mark words (at 8 * lane + 6), a first touch that takes
// the lock; the bytes of some lanes are decided first. Every callback samples
// the active lanes once, to rejoin them at its end; the mask the runtime
// samples for a turn is what a branch on the slow path leaves: the slow lanes
// only. A fast lane must never sample it (it takes no part in the turns), and
// each slow lane samples it once more and is served exactly once, with a real
// address. The lock is free after every slow turn.
// RUN: %inputgen-gpu-cc -std=c11 -DINPUTGEN_GPU_TEST_LANES -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "Inputs/launch.h"
#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>

using namespace inputgen_gpu;

static uint64_t Mask;
static uint32_t Lane;
static unsigned Samples;
extern "C" uint64_t inputgen_test_active_lanes(void) {
  ++Samples;
  return Mask;
}
extern "C" uint32_t inputgen_test_lane_id(void) { return Lane; }

static void *loadWord(char *Argument, uint32_t L) {
  return __ig_pre_load(Argument + 8 * L + 6, 0, 4, 1,
                       INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX);
}

// Each lane of Lanes reads its own word. The lanes of Decided had their words
// decided before; the others are unseen. Checks the turns of one such step.
static void step(uint64_t Lanes, uint64_t Decided, uint64_t Seed) {
  auto G = createGenerationFactory({1, 1, 1024, 2, Seed});
  assert(G);
  Factory F = std::move(G).value();
  Mask = 1;
  Lane = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 520));
  assert(A);
  char *Real = reinterpret_cast<char *>(objectData(F, 0));
  for (uint32_t L = 0; L < 64; ++L)
    if (Decided >> L & 1) {
      Lane = L;
      Mask = uint64_t(1) << L;
      assert(loadWord(A, L) == Real + 8 * L + 6);
    }
  uint64_t Slow = Lanes & ~Decided;
  for (Lane = 0; Lane < 64; ++Lane) {
    if (!(Lanes >> Lane & 1))
      continue;
    // What the branch on the slow path leaves active: the slow lanes.
    Mask = Slow;
    unsigned Before = Samples;
    void *Served = loadWord(A, Lane);
    assert(Served == Real + 8 * Lane + 6 && !__ig_error_pending());
    // A fast lane samples the mask only to rejoin; a slow lane once more.
    assert(Samples - Before == (Slow >> Lane & 1 ? 2u : 1u));
    assert(launchState(F)->Lock == 0);
  }
}

int main() {
  uint64_t Seed = 0;
  const uint64_t Wide = ~uint64_t(0);
  for (uint64_t Lanes : {uint64_t(0x1), uint64_t(0xff), Wide, uint64_t(1) << 63,
                         uint64_t(0x0000100000400010)})
    for (uint64_t Decided :
         {uint64_t(0), Lanes, uint64_t(0x5555555555555555),
          uint64_t(0xaaaaaaaaaaaaaaaa), uint64_t(1) | uint64_t(1) << 63})
      step(Lanes, Decided, Seed++);
  return 0;
}
