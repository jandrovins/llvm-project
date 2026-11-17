// Hints from the constants a load is compared against. An exact hint
// (INPUTGEN_GPU_VALUE_EXACT_HINT) gives values from HintMin to HintMax even
// outside the integer range, within what the access holds; the range applies
// only when no such value exists. A plain hint never leaves the range. Values
// stay a function of the seed and the field.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <set>
#include <vector>

using namespace inputgen_gpu;

constexpr unsigned Fields = 256;
constexpr int Exact = INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_EXACT_HINT;

static FactoryConfig range(int64_t Min, int64_t Max, uint64_t Seed = 3) {
  FactoryConfig Config;
  Config.Seed = Seed;
  Config.IntMin = Min;
  Config.IntMax = Max;
  Config.ObjectBytes = Fields * 8;
  Config.ObjectsPerThread = 1;
  return Config;
}

// The integers read from each 8-byte field with the given access size, kind,
// hint and candidates, as signed integers of that size; empty if a load is an
// error.
static std::vector<int64_t> load(const FactoryConfig &Config, int Size, int Kind,
                                 int64_t HintMin, int64_t HintMax,
                                 const int64_t *Candidates = nullptr,
                                 int32_t Count = 0) {
  auto G = createGenerationFactory(Config);
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), Fields * 8));
  assert(A);
  std::vector<int64_t> Values;
  for (unsigned I = 0; I < Fields; ++I) {
    void *P = __ig_pre_load(A + I * 8, 0, Size, Size, Kind, HintMin, HintMax,
                            Candidates, Count);
    if (__ig_error_pending())
      return {};
    int64_t Value = 0;
    std::memcpy(&Value, P, Size);
    // Sign-extend from Size bytes.
    if (Size < 8)
      Value = int64_t(uint64_t(Value) << (64 - 8 * Size)) >> (64 - 8 * Size);
    Values.push_back(Value);
  }
  return Values;
}

static std::set<int64_t> distinct(const std::vector<int64_t> &Values) {
  return std::set<int64_t>(Values.begin(), Values.end());
}

static void checkExactIntervals() {
  // A plain hint outside the range changes nothing; an exact one is taken.
  assert(distinct(load(range(0, 16), 4, INPUTGEN_GPU_VALUE_INTEGER, 500,
                       501)) .size() > 2);
  for (int64_t V : load(range(0, 16), 4, INPUTGEN_GPU_VALUE_INTEGER, 500, 501))
    assert(V >= 0 && V <= 16);
  assert(distinct(load(range(0, 16), 4, Exact, 500, 501)) ==
         (std::set<int64_t>{500, 501}));
  // Inside the range, both kinds give the hint's values.
  assert(distinct(load(range(0, 16), 4, Exact, 13, 15)) ==
         (std::set<int64_t>{13, 14, 15}));
  // An exact hint is clipped to what the access holds: 100 fits an i8 whose
  // range, 500 to 600, it does not; the part of 120 to 200 that fits is 120 to
  // 127.
  assert(distinct(load(range(500, 600), 1, Exact, 100, 101)) ==
         (std::set<int64_t>{100, 101}));
  for (int64_t V : load(range(0, 16), 1, Exact, 120, 200))
    assert(V >= 120 && V <= 127);
  // With no value of the hint in the access, the range applies, and with no
  // value of the range either, the load is an error, as without a hint.
  for (int64_t V : load(range(0, 16), 1, Exact, 200, 300))
    assert(V >= 0 && V <= 16);
  assert(load(range(500, 600), 1, Exact, 200, 300).empty());
  // Negative constants and the extremes of an i64.
  assert(distinct(load(range(0, 16), 8, Exact, -9000, -8999)) ==
         (std::set<int64_t>{-9000, -8999}));
  assert(distinct(load(range(0, 16), 8, Exact, INT64_MAX - 1, INT64_MAX)) ==
         (std::set<int64_t>{INT64_MAX - 1, INT64_MAX}));
  // The same seed and field give the same value; another seed others.
  assert(load(range(0, 16, 5), 4, Exact, -1000, 1000) ==
         load(range(0, 16, 5), 4, Exact, -1000, 1000));
  assert(load(range(0, 16, 5), 4, Exact, -1000, 1000) !=
         load(range(0, 16, 6), 4, Exact, -1000, 1000));
}

int main() { checkExactIntervals(); }
