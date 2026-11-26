// An empty memset through a derived pointer touches no bytes. Compare the
// entire generated record with a run that skipped it, then use that record
// for checked replay of the run that issued it.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.skipped %t.empty
// RUN: cmp %t.skipped %t.empty
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <cstring>

using namespace inputgen_gpu;

static void run(Factory &F, bool IssueMemset) {
  void *Args = __ig_prepare_thread(F.data(), sizeof(void *));
  assert(Args);
  void *Field = __ig_pre_load(Args, 0, sizeof(void *), alignof(void *),
                              INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  uintptr_t Pointer;
  std::memcpy(&Pointer, Field, sizeof(Pointer));
  if (IssueMemset)
    __ig_memset(reinterpret_cast<void *>(Pointer + 4096), 0, 0, 0, 1, 0);
  assert(!__ig_error_pending());
}

int main(int, char **Argv) {
  for (int I = 0; I < 2; ++I) {
    auto Generated = createGenerationFactory({1, 1, 16, 2});
    assert(Generated);
    run(Generated.value(), I != 0);
    assert(!writeGenerationRecord(Argv[1 + I], Generated.value()));
  }
  auto Replay = createReplayFactory(Argv[1]);
  assert(Replay);
  run(Replay.value(), true);
}
