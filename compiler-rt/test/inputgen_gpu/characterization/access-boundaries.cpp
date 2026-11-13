// Check the boundaries that remain unchanged by rejecting other factory slices:
// ordinary memory, non-AS0 addresses and past-the-factory addresses pass through;
// invalid addresses within this slice fail in both generation and replay.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>

using namespace inputgen_gpu;

// __ig_pre_load with no hint, so it has __ig_pre_store's type.
static void *preLoad(void *P, int32_t AS, int64_t Size, int64_t Align,
                     int32_t Kind) {
  return __ig_pre_load(P, AS, Size, Align, Kind, INT64_MIN, INT64_MAX);
}

static int Global = 37;

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/0});
  assert(G);
  Factory Generated = std::move(G).value();
  assert(__ig_prepare_thread(Generated.data(), 8));
  assert(!writeGenerationRecord(Argv[1], Generated));
  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Recorded = std::move(R).value();

  using Callback = void *(*)(void *, int32_t, int64_t, int64_t, int32_t);
  for (const Factory *Original : {&Generated, &Recorded}) {
    for (Callback Fn : {preLoad, __ig_pre_store}) {
      Factory F = *Original;
      auto *A = static_cast<uint8_t *>(__ig_prepare_thread(F.data(), 8));
      assert(A);
      const auto Before = F.Bytes;
      int Local = 23;
      for (void *P : {static_cast<void *>(&Global), static_cast<void *>(&Local),
                      static_cast<void *>(F.data() + F.size())}) {
        assert(Fn(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER) == P);
        assert(!__ig_error_pending());
      }
      // Even a factory address is passed through for a non-generic AS.
      for (void *P : {static_cast<void *>(F.data()), static_cast<void *>(A)}) {
        assert(Fn(P, 1, 4, 4, INPUTGEN_GPU_VALUE_INTEGER) == P);
        assert(!__ig_error_pending());
      }
      assert(Global == 37 && Local == 23 && F.Bytes == Before);

      // Argument padding, mask, saved input, and an unallocated object slot.
      // Never execute the actual access after the callback has rejected it.
      for (unsigned Offset : {8, 64, 128, 192}) {
        F = *Original;
        A = static_cast<uint8_t *>(__ig_prepare_thread(F.data(), 8));
        assert(Fn(A + Offset, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER) ==
               A + Offset);
        auto Results = inspectThreadResults(F);
        assert(Results && Results.value()[0].ErrorCode == 3);
        assert(__ig_error_pending());
      }
    }
  }
}
