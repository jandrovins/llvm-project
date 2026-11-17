// The device allocation is shared with user code. Host inspection and record
// writing must use the host configuration even if the returned factory header
// has been overwritten. Observe results and records, not implementation calls.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static std::string contents(const std::string &Path) {
  std::ifstream In(Path, std::ios::binary);
  assert(In);
  return std::string(std::istreambuf_iterator<char>(In), {});
}

static void checkResults(const Factory &F) {
  auto Results = inspectThreadResults(F);
  assert(Results && Results.value().size() == 2);
  for (unsigned I = 0; I != 2; ++I) {
    assert(Results.value()[I].ErrorCode == 0);
    assert(Results.value()[I].Kind == ResultKind::Integer);
    assert(Results.value()[I].ResultBits[0] == 100 + I);
  }
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 2, 64, 2, 9, 7, 7});
  assert(G);
  Factory F = std::move(G).value();
  for (unsigned I = 0; I != 2; ++I) {
    Thread = I;
    void *A = __ig_prepare_thread(F.data(), 8);
    assert(A);
    void *P = *static_cast<void **>(__ig_pre_load(
        A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
    assert(*static_cast<int *>(__ig_pre_load(P, 0, 4, 4,
                                             INPUTGEN_GPU_VALUE_INTEGER,
                                             INT64_MIN, INT64_MAX)) == 7);
    __ig_store_result(100 + I, 0, INPUTGEN_GPU_VALUE_INTEGER);
    assert(!__ig_error_pending());
  }
  checkResults(F);
  assert(!writeGenerationRecord(Argv[1], F));
  const std::string Expected = contents(Argv[1]);

  // No callbacks run after corruption: this is the buffer returned to the
  // host, whose separate configuration remains authoritative.
  for (int Byte : {0, 255}) {
    std::memset(F.data(), Byte, sizeof(InputGenGPUFactoryHeader));
    checkResults(F);
    const std::string Again = std::string(Argv[1]) + ".again";
    assert(!writeGenerationRecord(Again, F));
    assert(contents(Again) == Expected);
    auto R = createReplayFactory(Again);
    assert(R);
    Factory Replay = std::move(R).value();
    for (unsigned I = 0; I != 2; ++I) {
      Thread = I;
      void *A = __ig_prepare_thread(Replay.data(), 8);
      assert(A);
      void *P = *static_cast<void **>(__ig_pre_load(
          A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
      assert(*static_cast<int *>(__ig_pre_load(P, 0, 4, 4,
                                               INPUTGEN_GPU_VALUE_INTEGER,
                                               INT64_MIN, INT64_MAX)) == 7);
      __ig_store_result(100 + I, 0, INPUTGEN_GPU_VALUE_INTEGER);
      assert(!__ig_error_pending());
    }
    std::memset(Replay.data(), Byte, sizeof(InputGenGPUFactoryHeader));
    checkResults(Replay);
  }
}
