// Checked replay must check accesses even after loading a valid record. Exercise
// loads, stores and memset through the real runtime, and observe errors through
// the codec; no record or factory offsets are assumed here.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include "../Inputs/tokens.h"
#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static char *pointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

// A failed load gives back its argument.
static void load(char *P, int Size, int Align) {
  void *Checked = __ig_pre_load(P, 0, Size, Align, INPUTGEN_GPU_VALUE_INTEGER,
                                INT64_MIN, INT64_MAX);
  assert(__ig_error_pending() ? Checked == P : Checked != P);
}

// The real address of a token, for looking at the object's bytes.
static char *data(char *Token) {
  return static_cast<char *>(realAddress(Token));
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 64, 3, 0, 7, 7});
  assert(G);
  Factory Generated = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(Generated.data(), 16));
  assert(A);
  char *P = pointer(A);
  load(P, 4, 4);
  assert(*reinterpret_cast<int *>(data(P)) == 7 && !__ig_error_pending());
  assert(!writeGenerationRecord(Argv[1], Generated));

  for (int Operation = 0; Operation != 3; ++Operation) {
    for (int Boundary = 0; Boundary != 4; ++Boundary) {
      auto R = createReplayFactory(Argv[1]);
      assert(R);
      Factory Replay = std::move(R).value();
      A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
      assert(A);
      P = pointer(A);
      load(P, 4, 4);
      char *PData = data(P);
      assert(*reinterpret_cast<int *>(PData) == 7 && !__ig_error_pending());

      // The argument object's limit, another object's limit, a straddling
      // access, and a misaligned access. Memset has no alignment requirement,
      // so its fourth case crosses the argument object's limit instead.
      char *Bad[] = {A + 16, P + 64, P + 62, P + 1};
      if (Operation == 2)
        Bad[3] = A + 14;
      // A failed callback must neither generate nor overwrite object data.
      char Before[64];
      std::memcpy(Before, PData, sizeof(Before));
      if (Operation == 0)
        load(Bad[Boundary], 4, Boundary == 2 ? 1 : 4);
      else if (Operation == 1)
        assert(__ig_pre_store(Bad[Boundary], 0, 4, Boundary == 2 ? 1 : 4,
                              INPUTGEN_GPU_VALUE_INTEGER) == Bad[Boundary]);
      else
        __ig_memset(Bad[Boundary], 0, 0, 4, 1, 0);
      assert(std::memcmp(Before, PData, sizeof(Before)) == 0);
      assert(__ig_error_pending());
      auto Results = inspectThreadResults(Replay);
      assert(Results && Results.value()[0].ErrorCode == 3);

      // A later missing input is error 4, but the first error must win.
      load(P + 8, 4, 4);
      Results = inspectThreadResults(Replay);
      assert(Results && Results.value()[0].ErrorCode == 3);
      assert(std::memcmp(Before, PData, sizeof(Before)) == 0);
    }
  }
}
