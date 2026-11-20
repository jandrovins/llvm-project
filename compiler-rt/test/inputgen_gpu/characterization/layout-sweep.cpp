// Observe every slice and object address independently of the offset helpers,
// through the real addresses the runtime gives for its tokens.
// Use sizeof so a versioned header change does not freeze the old layout.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include "../Inputs/tokens.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>

using namespace inputgen_gpu;

static unsigned Team, Thread;
extern "C" unsigned inputgen_test_team() { return Team; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static void checkSlices(Factory &F) {
  const auto &C = F.Config;
  const uint64_t RelationsBytes =
      (C.ObjectsPerThread - 1) * sizeof(InputGenGPUFactoryPointerRelation);
  // Object storage and slices start 16-byte aligned (version 14).
  const uint64_t DataAt =
      (sizeof(InputGenGPUFactorySliceHeader) + RelationsBytes + 15) & ~15ull;
  const uint64_t SlicesAt = (sizeof(InputGenGPUFactoryHeader) + 15) & ~15ull;
  const uint64_t SliceBytes = DataAt + 3 * C.ObjectBytes * C.ObjectsPerThread;
  const unsigned Count = C.NumTeamsX * C.NumThreadsX;
  assert(F.size() == SlicesAt + Count * SliceBytes);
  std::vector<uint8_t *> LastBytes;
  for (unsigned I = 0; I < Count; ++I) {
    Team = I / C.NumThreadsX;
    Thread = I % C.NumThreadsX;
    uint8_t *Start =
        F.data() + SlicesAt + I * SliceBytes;
    // Preparing this slice cannot clobber the header or an earlier slice.
    const std::vector<uint8_t> Before(F.data(), Start);
    auto *Object = static_cast<uint8_t *>(__ig_prepare_thread(F.data(), 8));
    auto Real = [](uint8_t *Token) {
      return static_cast<uint8_t *>(realAddress(Token));
    };
    assert(Real(Object) == Start + DataAt);
    // Object storage begins at the slice header plus its relations, rounded
    // up to 16 bytes, and is 16-byte aligned in the factory.
    assert(Start + ((sizeof(InputGenGPUFactorySliceHeader) + RelationsBytes +
                     15) & ~uint64_t(15)) ==
               Real(Object) &&
           (uintptr_t)(Real(Object) - F.data()) % 16 == 0);
    for (unsigned J = 1; J < C.ObjectsPerThread; ++J) {
      auto *Next = *static_cast<uint8_t **>(__ig_pre_load(
          Object, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
      // The preceding data, mask and saved-input regions all fit before Next.
      assert(Real(Next) == Real(Object) + 3 * C.ObjectBytes);
      Object = Next;
    }
    assert(Real(Object) + 3 * C.ObjectBytes == Start + SliceBytes);
    if (I + 1 == Count)
      assert(Real(Object) + 3 * C.ObjectBytes == F.data() + F.size());
    uint8_t *Last = Object + (C.ObjectsPerThread == 1 ? 8 : C.ObjectBytes) - 1;
    assert(*static_cast<uint8_t *>(__ig_pre_load(Last, 0, 1, 1,
                                                 INPUTGEN_GPU_VALUE_INTEGER,
                                                 INT64_MIN, INT64_MAX)) <= 16);
    *static_cast<uint8_t *>(
        __ig_pre_store(Last, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER)) = 40 + I;
    LastBytes.push_back(Last);
    assert(!__ig_error_pending());
    assert(std::equal(Before.begin(), Before.end(), F.data()));
  }
  // Distinct slices remain distinct after all other slices have been used.
  for (unsigned I = 0; I < Count; ++I) {
    Team = I / C.NumThreadsX;
    Thread = I % C.NumThreadsX;
    assert(*static_cast<uint8_t *>(
               __ig_pre_load(LastBytes[I], 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER,
                             INT64_MIN, INT64_MAX)) == 40 + I);
    assert(!__ig_error_pending());
  }
  auto Results = inspectThreadResults(F);
  assert(Results && Results.value().size() == Count);
  for (const auto &Result : Results.value())
    assert(!Result.ErrorCode);
}

int main(int, char **Argv) {
  for (unsigned Teams : {1, 2, 3})
    for (unsigned Threads : {1, 3})
      for (uint64_t ObjectBytes : {16, 48, 128})
        for (unsigned Slots : {1, 2, 5}) {
          auto G = createGenerationFactory(
              {Teams, Threads, ObjectBytes, Slots, /*Seed=*/0});
          assert(G);
          Factory F = std::move(G).value();
          checkSlices(F);
          assert(!writeGenerationRecord(Argv[1], F));
          auto R = createReplayFactory(Argv[1]);
          assert(R);
          Factory Replay = std::move(R).value();
          checkSlices(Replay);
        }

  // Invalid geometry must be rejected before attempting a large allocation.
  for (FactoryConfig C : {FactoryConfig{0, 1, 8, 1},
                          {1, 0, 8, 1},
                          {1, 1, 0, 1},
                          {1, 1, 7, 1},
                          {1, 1, 8, 0},
                          {1, 1, uint64_t(UINT32_MAX) + 1, 1},
                          {UINT32_MAX, 2, 8, 1},
                          {1, 1, 0xfffffff0ULL, UINT32_MAX},
                          {UINT32_MAX, 1, 0xfffffff0ULL, 1}}) {
    auto G = createGenerationFactory(C);
    assert(!G && G.error().message() == "invalid InputGen factory layout");
  }
}
