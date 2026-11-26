// Observe every object address and each thread's result slot independently of
// the offset helpers, through the real addresses the runtime gives for its
// tokens. Use sizeof so a versioned header change does not freeze the old
// layout.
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

// ObjectBytes is the generation's, which a replay of its record does not keep.
static void checkLaunch(Factory &F, uint64_t ObjectBytes) {
  const auto &C = F.Config;
  // The launch state and the pool start 16-byte aligned (version 17): the
  // header, the launch state, a result slot per thread and a table row per
  // object after the first, then the pool's three regions of PoolBytes. A
  // generation's pool is by default 16 objects of ObjectBytes and starts with
  // ObjectBytes for object 0, which every thread shares; the other objects
  // follow in the order their pointers are first loaded. A replay's pool holds
  // exactly the recorded objects: object 0 in 16 bytes for its 8 bytes of
  // arguments, then each other object at its recorded capacity (version 19):
  // 16 for one the run touched only at its pointer field, ObjectBytes for the
  // last when each thread wrote a byte of it, 16 when none did.
  const unsigned Count = C.NumTeamsX * C.NumThreadsX;
  const uint32_t N = C.MaxObjects;
  const uint64_t SlotsAt = ((sizeof(InputGenGPUFactoryHeader) + 15) & ~15ull) +
                           sizeof(InputGenGPULaunchState);
  // Then, since version 19, a piece row per object after the first.
  const uint64_t PoolAt =
      ((SlotsAt + Count * sizeof(InputGenGPUResultSlot) +
        (N - 1) * sizeof(InputGenGPUFactoryPointerRelation) + 15) &
       ~15ull) +
      (N - 1) * sizeof(InputGenGPUObjectPieces);
  const bool Replay = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data())
                          ->Mode == INPUTGEN_MODE_REPLAY;
  // Each thread writes its own byte of the last object, counted from its end,
  // when the object has room for one per thread.
  const bool Own = Count <= (N == 1 ? 8 : ObjectBytes);
  const uint64_t LastCapacity = Own ? ObjectBytes : 16;
  const uint64_t PoolBytes =
      Replay ? (N == 1 ? 16 : 16 + (N - 2) * 16 + LastCapacity)
             : 16 * ObjectBytes;
  assert(C.PoolBytes == PoolBytes);
  // Where object J starts in the pool.
  auto Place = [&](uint64_t J) -> uint64_t {
    if (Replay)
      return J ? 16 + (J - 1) * 16 : 0;
    return J * ObjectBytes;
  };
  uint8_t *const Pool = F.data() + PoolAt;
  assert(F.size() == PoolAt + 3 * PoolBytes);
  const uint64_t LastBytes =
      N == 1 ? 8 : (Replay ? LastCapacity : ObjectBytes);
  std::vector<uint8_t *> Mine;
  for (unsigned I = 0; I < Count; ++I) {
    Team = I / C.NumThreadsX;
    Thread = I % C.NumThreadsX;
    // Preparing a thread changes nothing but its own result slot.
    const std::vector<uint8_t> Before(F.data(), F.data() + F.size());
    auto *Object = static_cast<uint8_t *>(__ig_prepare_thread(F.data(), 8));
    std::vector<uint8_t> Now(F.data(), F.data() + F.size());
    const uint64_t SlotAt = SlotsAt + I * sizeof(InputGenGPUResultSlot);
    std::memcpy(&Now[SlotAt], &Before[SlotAt], sizeof(InputGenGPUResultSlot));
    // The first thread sets the launch's argument size.
    if (!I && !Replay) {
      const uint64_t ArgumentsAt =
          SlotsAt - sizeof(InputGenGPULaunchState) +
          offsetof(InputGenGPULaunchState, ArgumentBytes);
      std::memcpy(&Now[ArgumentsAt], &Before[ArgumentsAt], 8);
    }
    assert(Now == Before);
    auto Real = [](uint8_t *Token) {
      return static_cast<uint8_t *>(realAddress(Token));
    };
    assert(Real(Object) == Pool + Place(0) &&
           (uintptr_t)(Real(Object) - F.data()) % 16 == 0);
    for (unsigned J = 1; J < N; ++J) {
      auto *Next = *static_cast<uint8_t **>(__ig_pre_load(
          Object, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
      assert(Real(Next) == Pool + Place(J));
      Object = Next;
    }
    assert(Real(Object) + LastBytes <= Pool + PoolBytes);
    if (Own) {
      uint8_t *Byte = Object + LastBytes - 1 - I;
      assert(*static_cast<uint8_t *>(
                 __ig_pre_load(Byte, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER,
                               INT64_MIN, INT64_MAX)) <= 16);
      *static_cast<uint8_t *>(
          __ig_pre_store(Byte, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER)) = 40 + I;
      Mine.push_back(Byte);
    }
    assert(!__ig_error_pending());
  }
  // Each thread's byte keeps its value after every other thread has written.
  for (unsigned I = 0; I < Mine.size(); ++I) {
    Team = I / C.NumThreadsX;
    Thread = I % C.NumThreadsX;
    assert(*static_cast<uint8_t *>(
               __ig_pre_load(Mine[I], 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER,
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
          checkLaunch(F, ObjectBytes);
          assert(!writeGenerationRecord(Argv[1], F));
          auto R = createReplayFactory(Argv[1]);
          assert(R);
          Factory Replay = std::move(R).value();
          checkLaunch(Replay, ObjectBytes);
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
