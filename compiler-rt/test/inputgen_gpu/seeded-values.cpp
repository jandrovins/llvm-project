// Generated values are small, vary between fields, and depend only on the
// seed, the thread and the field: GPU thread I uses seed Seed + I.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

constexpr unsigned Fields = 16;

// The values the given thread reads from the argument object's first Fields
// 8-byte fields, all read with Kind.
static std::vector<double> generate(uint64_t Seed, unsigned ThreadIndex,
                                    int Kind) {
  auto G = createGenerationFactory({1, 2, Fields * 8, 1, Seed});
  assert(G);
  Factory F = std::move(G).value();
  Thread = ThreadIndex;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), Fields * 8));
  assert(A);
  std::vector<double> Values;
  for (unsigned I = 0; I < Fields; ++I) {
    int Size = Kind == INPUTGEN_GPU_VALUE_FLOAT ? 4 : 8;
    void *P = __ig_pre_load(A + I * 8, 0, Size, Size, Kind);
    if (Kind == INPUTGEN_GPU_VALUE_INTEGER)
      Values.push_back(double(*static_cast<uint64_t *>(P)));
    else if (Kind == INPUTGEN_GPU_VALUE_FLOAT)
      Values.push_back(*static_cast<float *>(P));
    else
      Values.push_back(*static_cast<double *>(P));
  }
  assert(!__ig_error_pending());
  return Values;
}

static bool allEqual(const std::vector<double> &Values) {
  for (double Value : Values)
    if (Value != Values[0])
      return false;
  return true;
}

int main() {
  for (int Kind : {INPUTGEN_GPU_VALUE_INTEGER, INPUTGEN_GPU_VALUE_FLOAT,
                   INPUTGEN_GPU_VALUE_DOUBLE}) {
    std::vector<double> Values = generate(7, 0, Kind);
    assert(!allEqual(Values));
    // Integers are 0 to 15, and floating-point values multiples of 1/16 below
    // 16.
    for (double Value : Values) {
      assert(Value >= 0 && Value < 16);
      double Step = Kind == INPUTGEN_GPU_VALUE_INTEGER ? 1 : 1.0 / 16;
      assert(Value / Step == double(int64_t(Value / Step)));
    }
    // The same seed and thread give the same values; another seed or another
    // thread does not.
    assert(generate(7, 0, Kind) == Values);
    assert(generate(8, 0, Kind) != Values);
    assert(generate(7, 1, Kind) != Values);
    // Thread 1 uses seed 7 + 1.
    assert(generate(7, 1, Kind) == generate(8, 0, Kind));
  }
}
