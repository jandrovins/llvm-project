// A replay load spanning input, program-written and unseen bytes must fail
// without generating or changing any data, wherever the unseen bytes lie.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "../Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

// The program holds tokens; the test looks at the factory's bytes through
// object 0's real address.
static void read(char *P, unsigned Size) {
  __ig_pre_load(P, 0, Size, 1, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                INT64_MAX);
}

int main(int, char **Argv) {
  // Every possible position of one recorded byte and a different written byte
  // in a four-byte access; the other two bytes are absent from the record.
  for (unsigned Input = 0; Input < 4; ++Input) {
    for (unsigned Written = 0; Written < 4; ++Written) {
      if (Input == Written)
        continue;
      auto G = createGenerationFactory({1, 1, 64, 1, 7, 42, 42});
      assert(G);
      Factory F = std::move(G).value();
      char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
      assert(A);
      read(A + Input, 1);
      assert(objectData(F.data(), 1, 64, 0, 0)[Input] == 42 &&
             !__ig_error_pending());
      assert(!writeGenerationRecord(Argv[1], F));

      auto R = createReplayFactory(Argv[1]);
      assert(R);
      Factory Replay = std::move(R).value();
      A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 8));
      assert(A);
      read(A + Input, 1);
      *static_cast<char *>(__ig_pre_store(A + Written, 0, 1, 1,
                                          INPUTGEN_GPU_VALUE_INTEGER)) = 73;
      read(A + Written, 1);
      assert(!__ig_error_pending());
      char *Data = objectData(Replay.data(), 1, 64, 0, 0);
      char Before[4];
      std::memcpy(Before, Data, sizeof(Before));
      assert(Before[Input] == 42 && Before[Written] == 73);
      read(A, 4);
      auto Results = inspectThreadResults(Replay);
      assert(Results &&
             Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
      assert(__ig_error_pending());
      assert(std::memcmp(Data, Before, sizeof(Before)) == 0);
    }
  }
}
