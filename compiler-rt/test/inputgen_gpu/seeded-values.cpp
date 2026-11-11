// Generated values vary between fields and depend only on the seed, the
// ranges, the thread and the field: GPU thread I uses seed Seed + I. Integers
// lie in their inclusive range, 0 to 16 by default; floating-point values are
// 513 evenly spaced points of theirs, multiples of 1/16 from -16 to 16 by
// default.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

constexpr unsigned Fields = 32;

// The values the given thread reads from the argument object's first Fields
// 8-byte fields, all read with Kind. Integers are read as int64_t.
static std::vector<double> generate(FactoryConfig Config, unsigned ThreadIndex,
                                    int Kind) {
  Config.NumTeams = 1;
  Config.NumThreads = 2;
  Config.ObjectBytes = Fields * 8;
  Config.ObjectsPerThread = 1;
  auto G = createGenerationFactory(Config);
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
      Values.push_back(double(*static_cast<int64_t *>(P)));
    else if (Kind == INPUTGEN_GPU_VALUE_FLOAT)
      Values.push_back(*static_cast<float *>(P));
    else
      Values.push_back(*static_cast<double *>(P));
  }
  assert(!__ig_error_pending());
  return Values;
}

static FactoryConfig withSeed(uint64_t Seed) {
  FactoryConfig Config;
  Config.Seed = Seed;
  return Config;
}

static FactoryConfig withRange(int64_t Min, int64_t Max) {
  FactoryConfig Config;
  Config.Seed = 7;
  Config.IntMin = Min;
  Config.IntMax = Max;
  return Config;
}

static FactoryConfig withFloats(double Min, double Max) {
  FactoryConfig Config;
  Config.Seed = 7;
  Config.FloatMin = Min;
  Config.FloatMax = Max;
  return Config;
}

static bool allEqual(const std::vector<double> &Values) {
  for (double Value : Values)
    if (Value != Values[0])
      return false;
  return true;
}

static bool allIn(const std::vector<double> &Values, double Min, double Max) {
  for (double Value : Values)
    if (Value < Min || Value > Max)
      return false;
  return true;
}

int main() {
  // The default range.
  assert(FactoryConfig().IntMin == 0 && FactoryConfig().IntMax == 16);
  std::vector<double> Ints =
      generate(withSeed(7), 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!allEqual(Ints) && allIn(Ints, 0, 16));

  // Other ranges, including negative ones, a single value and every int64_t.
  std::vector<double> Negative =
      generate(withRange(-5, -2), 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!allEqual(Negative) && allIn(Negative, -5, -2));
  std::vector<double> Single =
      generate(withRange(7, 7), 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(allEqual(Single) && Single[0] == 7);
  std::vector<double> Full =
      generate(withRange(INT64_MIN, INT64_MAX), 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!allEqual(Full) && !allIn(Full, -1000, 1000));

  // Floating-point values are multiples of 1/16 from -16 to 16 by default, and
  // include negative ones.
  for (int Kind : {INPUTGEN_GPU_VALUE_FLOAT, INPUTGEN_GPU_VALUE_DOUBLE}) {
    std::vector<double> Values = generate(withSeed(7), 0, Kind);
    assert(!allEqual(Values) && allIn(Values, -16, 16) &&
           !allIn(Values, 0, 16));
    for (double Value : Values)
      assert(Value * 16 == double(int64_t(Value * 16)));
  }

  // Other floating-point ranges, and a single value.
  for (int Kind : {INPUTGEN_GPU_VALUE_FLOAT, INPUTGEN_GPU_VALUE_DOUBLE}) {
    std::vector<double> Values = generate(withFloats(-2, -1), 0, Kind);
    assert(!allEqual(Values) && allIn(Values, -2, -1));
    Values = generate(withFloats(0.5, 0.5), 0, Kind);
    assert(allEqual(Values) && Values[0] == 0.5);
  }

  // The same seed, ranges and thread give the same values; another seed or
  // another thread does not. Thread 1 uses seed 7 + 1.
  for (int Kind : {INPUTGEN_GPU_VALUE_INTEGER, INPUTGEN_GPU_VALUE_FLOAT,
                   INPUTGEN_GPU_VALUE_DOUBLE}) {
    std::vector<double> Values = generate(withSeed(7), 0, Kind);
    assert(generate(withSeed(7), 0, Kind) == Values);
    assert(generate(withSeed(8), 0, Kind) != Values);
    assert(generate(withSeed(7), 1, Kind) != Values);
    assert(generate(withSeed(7), 1, Kind) == generate(withSeed(8), 0, Kind));
  }

  // A minimum above the maximum is rejected before anything is generated.
  // The geometry is valid, so the range is what is rejected.
  FactoryConfig Inverted = withRange(5, 4);
  Inverted.ObjectBytes = 8;
  auto G = createGenerationFactory(Inverted);
  assert(!G && G.error().message() ==
                   "invalid integer range: minimum 5 is above maximum 4");
  // So is a floating-point range with its minimum above its maximum, or one that
  // is not finite as a float.
  for (FactoryConfig Bad : {withFloats(1, 0), withFloats(0, 1e39),
                            withFloats(-INFINITY, 0), withFloats(NAN, 0)}) {
    Bad.ObjectBytes = 8;
    G = createGenerationFactory(Bad);
    assert(!G && G.error().message().find("invalid floating-point range") == 0);
  }
}
