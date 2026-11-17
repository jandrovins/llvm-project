// Exercise both hardware-ID branches without a GPU. Only the register reads
// are substituted: observe slice isolation and failures through callbacks and
// the public codec API, without using any factory headers or offset helpers.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.nvptx.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.nvptx.o -o %t.nvptx
// RUN: %t.nvptx %t.nvptx.record
// RUN: %inputgen-gpu-cc -std=c11 -D__AMDGCN__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.amdgpu.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.amdgpu.o -o %t.amdgpu
// RUN: %t.amdgpu %t.amdgpu.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <string>

using namespace inputgen_gpu;

static unsigned Team, Thread;
extern "C" unsigned inputgen_test_team() { return Team; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static void select(unsigned I) {
  Team = I / 3;
  Thread = I % 3;
}

static char *pointer(char *Field) {
  return *static_cast<char **>(
      __ig_pre_load(Field, 0, 8, 8, 4, INT64_MIN, INT64_MAX));
}

static unsigned read(char *P) {
  return *static_cast<unsigned *>(
      __ig_pre_load(P, 0, 4, 4, 1, INT64_MIN, INT64_MAX));
}

// What seed 0 gives each thread for the same field: thread I uses seed I.
static const unsigned Generated[6] = {12, 8, 14, 8, 0, 15};

int main(int, char **Argv) {
  auto G = createGenerationFactory({2, 3, 64, 2, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *Arguments[6];
  for (unsigned I = 0; I < 6; ++I) {
    select(I);
    Arguments[I] = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
    assert(Arguments[I]);
    char *P = pointer(Arguments[I]);
    assert(read(P) == Generated[I]);
    *static_cast<unsigned *>(__ig_pre_store(P, 0, 4, 4, 1)) = 100 + I;
    __ig_store_result(100 + I, 0, INPUTGEN_GPU_VALUE_INTEGER);
  }
  // Revisit earlier threads after every slice has been written. Reading the
  // pointer field again must reach that thread's own object and stored value.
  for (unsigned I = 0; I < 6; ++I) {
    select(I);
    assert(read(pointer(Arguments[I])) == 100 + I);
    assert(!__ig_error_pending());
  }
  auto Results = inspectThreadResults(F);
  assert(Results && Results.value().size() == 6);
  for (unsigned I = 0; I < 6; ++I) {
    assert(Results.value()[I].ErrorCode == 0);
    assert(Results.value()[I].Kind == ResultKind::Integer);
    assert(Results.value()[I].ResultBits[0] == 100 + I);
  }
  // Wrong hardware IDs cannot prepare a slice or modify another thread's
  // slice. In particular, thread 3 of team 0 must not become team 1/thread 0.
  const auto Before = F.Bytes;
  Team = 0;
  Thread = 3;
  assert(!__ig_prepare_thread(F.data(), 8));
  Team = 2;
  Thread = 0;
  assert(!__ig_prepare_thread(F.data(), 8));
  assert(F.Bytes == Before);
  assert(!writeGenerationRecord(Argv[1], F));

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  // Reverse visitation must still restore each overwritten input, rather than
  // generation's final value, and every slice must prepare before inspection.
  for (unsigned N = 6; N; --N) {
    select(N - 1);
    char *A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 8));
    assert(A && read(pointer(A)) == Generated[N - 1] && !__ig_error_pending());
    if (N > 1) {
      Results = inspectThreadResults(Replay);
      assert(!Results && Results.error().message() ==
                             "device GPU thread 0 has an invalid factory slice");
    }
  }
  assert(inspectThreadResults(Replay));
}
