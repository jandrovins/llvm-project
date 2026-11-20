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

int main(int, char **Argv) {
  // Header: 120 bytes, padded to 128. Then a slice per thread: its 48-byte
  // header and a 32-byte table row per object after the first, padded to 16
  // (version 16). Then the pool's three regions of PoolBytes, by default the
  // thread count times the larger of 6 and Slots, times ObjectBytes. A
  // generation's pool starts with an ObjectBytes block for each thread's object
  // 0, then each object takes ObjectBytes, in the order its pointer is first
  // loaded. A replay's pool holds the recorded objects only: object 0 in 16
  // bytes for its 8 bytes of arguments, then each object at its size.
  for (uint64_t ObjectBytes : {16, 48, 128}) {
    for (uint32_t Slots : {1, 2, 5, 7}) {
      uint64_t SliceBytes = (48 + 32 * (Slots - 1) + 15) & ~uint64_t(15);
      uint64_t Grants = Slots > 6 ? Slots : 6;
      auto Multi =
          createGenerationFactory({3, 2, ObjectBytes, Slots, /*Seed=*/0});
      assert(Multi && Multi.value().size() ==
                          128 + 6 * SliceBytes + 3 * 6 * Grants * ObjectBytes);

      auto G = createGenerationFactory({1, 1, ObjectBytes, Slots, /*Seed=*/0});
      assert(G);
      Factory F = std::move(G).value();
      assert(F.size() == 128 + SliceBytes + 3 * Grants * ObjectBytes);
      char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
      char *Data0 = static_cast<char *>(realAddress(A));
      assert(Data0 == reinterpret_cast<char *>(F.data()) + 128 + SliceBytes);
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
      auto R = createReplayFactory(Argv[1]);
      uint64_t Recorded = 16 + (Slots - 1) * ObjectBytes;
      assert(R && R.value().size() == 128 + SliceBytes + 3 * Recorded);
      Factory Replay = std::move(R).value();
      Object = static_cast<char *>(__ig_prepare_thread(Replay.data(), 8));
      for (uint32_t I = 1; I < Slots; ++I)
        Object = *static_cast<char **>(
            __ig_pre_load(Object, 0, 8, 8, 4, INT64_MIN, INT64_MAX));
      Last = Object + (Slots == 1 ? 8 : ObjectBytes) - 1;
      assert(*static_cast<unsigned char *>(__ig_pre_load(
                 Last, 0, 1, 1, 1, INT64_MIN, INT64_MAX)) == Value);
      assert(!__ig_error_pending());
    }
  }
}
