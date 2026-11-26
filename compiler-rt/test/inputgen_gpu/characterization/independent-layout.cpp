// Check the factory layout independently of its offset helpers, through the
// allocation size and the real addresses the runtime gives for its tokens.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include "../Inputs/tokens.h"
#include <cassert>
#include <cstdint>

using namespace inputgen_gpu;

// The offset of the pool in a factory of Threads threads and Objects object
// ids: the header (120 bytes, padded to 128), the 192-byte launch state (its
// lock alone in the first 128), a 32-byte result slot per thread, a 32-byte
// table row per object after the first (version 17), then a 128-byte piece
// row per object after the first (version 19); every part is a multiple of
// 16.
static uint64_t poolAt(uint64_t Threads, uint64_t Objects) {
  return 128 + 192 + 32 * Threads + 32 * (Objects - 1) + 128 * (Objects - 1);
}

int main(int, char **Argv) {
  // After the table come the pool's three regions of PoolBytes, by default 16
  // objects of ObjectBytes. A generation's pool starts with ObjectBytes for
  // object 0, which every thread shares, then each object takes ObjectBytes,
  // in the order its pointer is first loaded. A replay's pool holds the
  // recorded objects only: object 0 in 16 bytes for its 8 bytes of arguments,
  // then each object at its recorded capacity.
  for (uint64_t ObjectBytes : {16, 48, 128}) {
    for (uint32_t Slots : {1, 2, 5, 7}) {
      auto Multi =
          createGenerationFactory({3, 2, ObjectBytes, Slots, /*Seed=*/0});
      assert(Multi && Multi.value().size() ==
                          poolAt(6, Slots) + 3 * 16 * ObjectBytes);

      auto G = createGenerationFactory({1, 1, ObjectBytes, Slots, /*Seed=*/0});
      assert(G);
      Factory F = std::move(G).value();
      assert(F.size() == poolAt(1, Slots) + 3 * 16 * ObjectBytes);
      char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
      char *Data0 = static_cast<char *>(realAddress(A));
      assert(Data0 == reinterpret_cast<char *>(F.data()) + poolAt(1, Slots));
      char *Object = A;
      for (uint32_t I = 1; I < Slots; ++I) {
        char *Target = *static_cast<char **>(
            __ig_pre_load(Object, 0, 8, 8, 4, INT64_MIN, INT64_MAX));
        assert(realAddress(Target) == Data0 + I * ObjectBytes);
        Object = Target;
      }
      // The last byte of the last object's data is usable, including when the
      // arguments are the only object. No mask or saved bytes count as data.
      char *Last = Object + (Slots == 1 ? 8 : ObjectBytes) - 1;
      unsigned char Value = *static_cast<unsigned char *>(
          __ig_pre_load(Last, 0, 1, 1, 1, INT64_MIN, INT64_MAX));
      assert(Value <= 16);
      __ig_store_result(0xfedcba9876543210ULL, UINT64_MAX,
                        INPUTGEN_GPU_VALUE_INTEGER);
      auto Results = inspectThreadResults(F);
      assert(Results && Results.value().size() == 1);
      assert(Results.value()[0].ErrorCode == 0);
      assert(Results.value()[0].Kind == ResultKind::Integer);
      assert(Results.value()[0].ResultBits[0] == 0xfedcba9876543210ULL);
      assert(!writeGenerationRecord(Argv[1], F));
      // A replay packs each object at its recorded capacity (version 19): 16
      // for an object the run touched only at its 8-byte pointer field, all
      // ObjectBytes for the last, whose last byte it read.
      auto R = createReplayFactory(Argv[1]);
      uint64_t Recorded = Slots == 1 ? 16 : 16 + 16 * (Slots - 2) + ObjectBytes;
      assert(R && R.value().size() == poolAt(1, Slots) + 3 * Recorded);
      Factory Replay = std::move(R).value();
      Object = static_cast<char *>(__ig_prepare_thread(Replay.data(), 8));
      assert(realAddress(Object) ==
             reinterpret_cast<char *>(Replay.data()) + poolAt(1, Slots));
      for (uint32_t I = 1; I < Slots; ++I) {
        Object = *static_cast<char **>(
            __ig_pre_load(Object, 0, 8, 8, 4, INT64_MIN, INT64_MAX));
        assert(realAddress(Object) == reinterpret_cast<char *>(Replay.data()) +
                                          poolAt(1, Slots) + 16 + (I - 1) * 16);
      }
      Last = Object + (Slots == 1 ? 8 : ObjectBytes) - 1;
      assert(*static_cast<unsigned char *>(__ig_pre_load(
                 Last, 0, 1, 1, 1, INT64_MIN, INT64_MAX)) == Value);
      assert(!__ig_error_pending());
    }
  }
}
