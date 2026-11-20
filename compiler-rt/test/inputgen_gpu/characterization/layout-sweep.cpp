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
#include <cstddef>
#include <cstring>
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
  // Slices and the pool start 16-byte aligned (version 16): a slice is its
  // header and table, and the pool, after the last slice, has three regions
  // of PoolBytes. A generation's pool is by default the thread count times the
  // larger of 6 and ObjectsPerThread, times ObjectBytes, and starts with an
  // ObjectBytes block for each thread's object 0; the other objects follow, in
  // the order threads take them. A replay's pool holds exactly the recorded
  // objects, thread after thread: object 0 in 16 bytes for its 8 bytes of
  // arguments, then each other object at ObjectBytes.
  const uint64_t SliceBytes =
      (sizeof(InputGenGPUFactorySliceHeader) + RelationsBytes + 15) & ~15ull;
  const uint64_t SlicesAt = (sizeof(InputGenGPUFactoryHeader) + 15) & ~15ull;
  const unsigned Count = C.NumTeamsX * C.NumThreadsX;
  const uint32_t N = C.ObjectsPerThread;
  const bool Replay = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data())
                          ->Mode == INPUTGEN_MODE_REPLAY;
  const uint64_t ThreadBytes = 16 + (N - 1) * C.ObjectBytes;
  const uint64_t PoolBytes =
      Replay ? Count * ThreadBytes
             : Count * (N > 6 ? N : 6) * C.ObjectBytes;
  assert(C.PoolBytes == PoolBytes);
  // Where object J of thread I starts in the pool, and its size.
  auto Place = [&](uint64_t I, uint64_t J) -> uint64_t {
    if (Replay)
      return I * ThreadBytes + (J ? 16 + (J - 1) * C.ObjectBytes : 0);
    return J ? (Count + I * (N - 1) + J - 1) * C.ObjectBytes
             : I * C.ObjectBytes;
  };
  const uint64_t Object0Bytes = Replay ? 16 : C.ObjectBytes;
  uint8_t *const Pool = F.data() + SlicesAt + Count * SliceBytes;
  assert(F.size() == SlicesAt + Count * SliceBytes + 3 * PoolBytes);
  // The pool hands out blocks to every thread from one cursor in the factory
  // header, the only header word a thread's work changes.
  const size_t CursorAt = offsetof(InputGenGPUFactoryHeader, PoolTop);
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
    assert(Real(Object) == Pool + Place(I, 0) &&
           (uintptr_t)(Real(Object) - F.data()) % 16 == 0);
    for (unsigned J = 1; J < C.ObjectsPerThread; ++J) {
      auto *Next = *static_cast<uint8_t **>(__ig_pre_load(
          Object, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
      assert(Real(Next) == Pool + Place(I, J));
      Object = Next;
    }
    assert(Real(Object) + (N == 1 ? Object0Bytes : C.ObjectBytes) <=
           Pool + PoolBytes);
    uint8_t *Last = Object + (C.ObjectsPerThread == 1 ? 8 : C.ObjectBytes) - 1;
    assert(*static_cast<uint8_t *>(__ig_pre_load(Last, 0, 1, 1,
                                                 INPUTGEN_GPU_VALUE_INTEGER,
                                                 INT64_MIN, INT64_MAX)) <= 16);
    *static_cast<uint8_t *>(
        __ig_pre_store(Last, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER)) = 40 + I;
    LastBytes.push_back(Last);
    assert(!__ig_error_pending());
    std::vector<uint8_t> Now(F.data(), Start);
    std::memcpy(&Now[CursorAt], &Before[CursorAt], sizeof(uint64_t));
    assert(Now == Before);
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
