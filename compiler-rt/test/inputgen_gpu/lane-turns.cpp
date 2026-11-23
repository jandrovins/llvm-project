// The lanes of a warp or wavefront take turns at the lock: whatever the mask
// of active lanes, sparse ones and lane 63 of a wave64 included, each lane in
// it has its access served exactly once, in its turn. A lane the loop skipped
// would get its token back instead of a real address.
// RUN: %inputgen-gpu-cc -std=c11 -DINPUTGEN_GPU_TEST_LANES -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>

using namespace inputgen_gpu;

static uint64_t Mask;
static uint32_t Lane;
extern "C" uint64_t inputgen_test_active_lanes(void) { return Mask; }
extern "C" uint32_t inputgen_test_lane_id(void) { return Lane; }

int main() {
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  Mask = 1;
  Lane = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  assert(A);
  char *Real = reinterpret_cast<char *>(objectData(F, 0));
  for (uint64_t Active : {uint64_t(1), uint64_t(1) << 63,
                          (uint64_t(1) << 63) | 1, uint64_t(0x0000100000400010),
                          ~uint64_t(0)}) {
    Mask = Active;
    for (Lane = 0; Lane < 64; ++Lane) {
      if (!(Active >> Lane & 1))
        continue;
      void *Served = __ig_pre_load(A + 8, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER,
                                   INT64_MIN, INT64_MAX);
      assert(Served == Real + 8 && !__ig_error_pending());
    }
  }
  // The lock is free after every turn.
  assert(launchState(F)->Lock == 0);
}
