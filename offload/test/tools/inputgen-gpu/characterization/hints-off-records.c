// Compare entire hints-off GPU records with an explicitly unhinted callback
// trace on the host. Cover scalar arguments, comparison/count/index uses,
// mixed widths, a pointer field, default/custom ranges and seed wraparound in
// a multithread launch. This does not constrain any enabled hint rule.
//
// RUN: %inputgen-gpu-build sample -O0 %s %t -inputgen-gpu-hints=0
// RUN: %clang -std=c11 -D__NVPTX__ -include %S/../../../../../compiler-rt/test/inputgen_gpu/characterization/Inputs/hardware-ids.h -I%S/../../../../../compiler-rt/lib/inputgen_gpu -c %S/../../../../../compiler-rt/lib/inputgen_gpu/inputgen_gpu_runtime_state.c -o %t.runtime.o
// RUN: %clangxx -std=c++17 -DINPUTGEN_HOST_REFERENCE -I%S/../../../../../compiler-rt/include -I%S/../../../../../compiler-rt/lib/inputgen_gpu -x c++ %s %S/../../../../../compiler-rt/lib/inputgen_gpu/host/InputGenGPUCodec.cpp -x none %t.runtime.o -o %t.reference
// RUN: %t.reference %t
// RUN: %inputgen-gpu generate %t.generate --seed=0 --num-teams=2 --num-threads=2 --object-bytes=256 --objects-per-thread=3 --inputgen-data=%t.gpu
// RUN: cmp %t.gpu %t.default.0
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.default.0
// RUN: %inputgen-gpu generate %t.generate --seed=18446744073709551615 --num-teams=2 --num-threads=2 --object-bytes=256 --objects-per-thread=3 --inputgen-data=%t.gpu
// RUN: cmp %t.gpu %t.default.18446744073709551615
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.default.18446744073709551615
// RUN: %inputgen-gpu generate %t.generate --seed=0 --int-min=1 --int-max=9 --float-min=-0.3 --float-max=0.7 --num-teams=2 --num-threads=2 --object-bytes=256 --objects-per-thread=3 --inputgen-data=%t.gpu
// RUN: cmp %t.gpu %t.custom.0
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.custom.0
// RUN: %inputgen-gpu generate %t.generate --seed=18446744073709551615 --int-min=1 --int-max=9 --float-min=-0.3 --float-max=0.7 --num-teams=2 --num-threads=2 --object-bytes=256 --objects-per-thread=3 --inputgen-data=%t.gpu
// RUN: cmp %t.gpu %t.custom.18446744073709551615
// RUN: %inputgen-gpu replay-checked %t.generate --inputgen-data=%t.custom.18446744073709551615
// REQUIRES: inputgen-gpu-image, inputgen-gpu-runtime, inputgen-gpu-launcher

struct Data {
  int *Values;
  double Scale;
};

#ifndef INPUTGEN_HOST_REFERENCE

double sample(int Mode, int Count, int Index, float F, double D,
              const struct Data *P) {
  double Total = F;
  if (Mode == 7)
    Total += D;
  for (int J = 0; J < Count; ++J)
    Total += P->Values[Index + J];
  return Total + P->Scale;
}

#else

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstddef>
#include <cstring>
#include <string>

using namespace inputgen_gpu;

static unsigned Team, Thread;
extern "C" unsigned inputgen_test_team() { return Team; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

template<typename T> static T load(char *Address, int Kind) {
  T Value;
  std::memcpy(&Value,
              __ig_pre_load(Address, 0, sizeof(T), alignof(T), Kind, INT64_MIN,
                            INT64_MAX),
              sizeof(T));
  assert(!__ig_error_pending());
  return Value;
}

static void generate(Factory &F) {
  for (unsigned I = 0; I < 4; ++I) {
    Team = I / 2;
    Thread = I % 2;
    // The public entry signature occupies 32 bytes on the 64-bit targets.
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 32));
    assert(A);
    (void)load<int>(A, INPUTGEN_GPU_VALUE_INTEGER);
    int Count = load<int>(A + 4, INPUTGEN_GPU_VALUE_INTEGER);
    int Index = load<int>(A + 8, INPUTGEN_GPU_VALUE_INTEGER);
    (void)load<float>(A + 12, INPUTGEN_GPU_VALUE_FLOAT);
    (void)load<double>(A + 16, INPUTGEN_GPU_VALUE_DOUBLE);
    char *P = load<char *>(A + 24, INPUTGEN_GPU_VALUE_POINTER);
    for (int J = 0; J < Count; ++J) {
      char *Values = load<char *>(P, INPUTGEN_GPU_VALUE_POINTER);
      (void)load<int>(Values + (Index + J) * sizeof(int),
                      INPUTGEN_GPU_VALUE_INTEGER);
    }
    (void)load<double>(P + offsetof(Data, Scale), INPUTGEN_GPU_VALUE_DOUBLE);
  }
}

int main(int, char **Argv) {
  for (bool Custom : {false, true}) {
    for (uint64_t Seed : {uint64_t(0), UINT64_MAX}) {
      FactoryConfig Config{2, 2, 256, 3, Seed};
      if (Custom) {
        Config.IntMin = 1;
        Config.IntMax = 9;
        Config.FloatMin = -0.3;
        Config.FloatMax = 0.7;
      }
      auto G = createGenerationFactory(Config);
      assert(G);
      Factory F = std::move(G).value();
      generate(F);
      std::string Path = std::string(Argv[1]) +
                         (Custom ? ".custom." : ".default.") +
                         std::to_string(Seed);
      assert(!writeGenerationRecord(Path, F));
      auto R = createReplayFactory(Path);
      assert(R);
      Factory Replay = std::move(R).value();
      generate(Replay);
    }
  }
}

#endif
