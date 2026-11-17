// Generated values vary between fields and depend only on the seed, the
// ranges, the thread and the field: GPU thread I uses seed Seed + I. Integers
// lie in their inclusive range, 0 to 16 by default, and in what their access
// holds as a signed integer; floating-point values are the multiples of 1/16 in
// theirs, -16 to 16 by default.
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
  Config.NumTeamsX = 1;
  Config.NumThreadsX = 2;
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
    void *P =
        __ig_pre_load(A + I * 8, 0, Size, Size, Kind, INT64_MIN, INT64_MAX);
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

// The integers the given thread reads from the argument object's first Fields
// fields of Size bytes, as signed integers of that size.
static std::vector<int64_t> generateInts(FactoryConfig Config, int Size) {
  Config.NumTeamsX = 1;
  Config.NumThreadsX = 1;
  Config.ObjectBytes = Fields * 8;
  Config.ObjectsPerThread = 1;
  auto G = createGenerationFactory(Config);
  assert(G);
  Factory F = std::move(G).value();
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), Fields * 8));
  assert(A);
  std::vector<int64_t> Values;
  for (unsigned I = 0; I < Fields; ++I) {
    void *P = __ig_pre_load(A + I * Size, 0, Size, Size,
                            INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX);
    if (Size == 1)
      Values.push_back(*static_cast<int8_t *>(P));
    else if (Size == 2)
      Values.push_back(*static_cast<int16_t *>(P));
    else if (Size == 4)
      Values.push_back(*static_cast<int32_t *>(P));
    else
      Values.push_back(*static_cast<int64_t *>(P));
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

  // An integer keeps to what its access holds as a signed integer, so it reads
  // back as a value of the range. Any range is accepted; a load that no value of
  // it fits is error 5, and wider loads still get values.
  for (std::pair<int64_t, int64_t> Range :
       {std::pair<int64_t, int64_t>{256, 256}, {200, 1000}, {-1000, -129}}) {
    auto G =
        createGenerationFactory({1, 1, 64, 1, 7, Range.first, Range.second});
    assert(G);
    Factory F = std::move(G).value();
    Thread = 0;
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    int32_t Wide = *static_cast<int32_t *>(__ig_pre_load(
        A, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX));
    assert(Wide >= Range.first && Wide <= Range.second);
    assert(!__ig_error_pending());
    __ig_pre_load(A + 8, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                  INT64_MAX);
    auto Results = inspectThreadResults(F);
    assert(Results &&
           Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  }

  // An integer keeps to what its access holds as a signed integer, so it reads
  // back as a value of the range.
  for (int Size : {1, 2, 4, 8}) {
    int64_t Limit = Size == 8 ? INT64_MAX : (int64_t(1) << (8 * Size - 1)) - 1;
    for (std::pair<int64_t, int64_t> Range :
         {std::pair<int64_t, int64_t>{0, 100000},
          {-100000, -5},
          {127, INT64_MAX},
          {INT64_MIN, -128}}) {
      std::vector<int64_t> Values =
          generateInts(withRange(Range.first, Range.second), Size);
      for (int64_t Value : Values)
        assert(Value >= Range.first && Value <= Range.second &&
               Value >= -Limit - 1 && Value <= Limit);
    }
  }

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
    // Bounds that are not multiples of 1/16 hold the multiples between them.
    Values = generate(withFloats(0.1, 0.15), 0, Kind);
    assert(allEqual(Values) && Values[0] == 0.125);
    Values = generate(withFloats(-16, 0.1), 0, Kind);
    assert(allIn(Values, -16, 0.0625));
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
  Inverted.ObjectBytes = 16;
  auto G = createGenerationFactory(Inverted);
  assert(!G && G.error().message() ==
                   "invalid integer range: minimum 5 is above maximum 4");
  // So is a floating-point range with its minimum above its maximum, one beyond
  // 2^20 or not finite, or one with no multiple of 1/16.
  for (FactoryConfig Bad :
       {withFloats(1, 0), withFloats(0, 1e39), withFloats(-INFINITY, 0),
        withFloats(NAN, 0), withFloats(0.1, 0.1), withFloats(1e-50, 1e-50),
        withFloats(0, 1 << 21)}) {
    Bad.ObjectBytes = 16;
    G = createGenerationFactory(Bad);
    assert(!G && G.error().message().find("invalid floating-point range") == 0);
  }
}
