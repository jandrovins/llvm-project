// Hints from the constants a load is compared against. An exact hint
// (INPUTGEN_GPU_VALUE_EXACT_HINT) that lies wholly outside the integer range
// gives values from HintMin to HintMax within what the access holds; the range
// applies only when no such value exists. An exact hint with a value in the
// range keeps to the range, as a plain hint always does. Values
// stay a function of the seed and the field.
//
// Candidates come first: each one the access holds is generated, and so is a
// value equal to none of them, even when the range holds only candidates or
// nothing at all. Candidates the access cannot hold never come out.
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
  // A hint partly inside the range keeps to that part: a guard n > 0, hinted
  // -1 to 1, gives 0 or 1, and 10 to 30 gives 10 to 16.
  assert(distinct(load(range(0, 16), 4, Exact, -1, 1)) ==
         (std::set<int64_t>{0, 1}));
  for (int64_t V : load(range(0, 16), 4, Exact, 10, 30))
    assert(V >= 10 && V <= 16);
  // 20 to 22, close together but wholly outside, are taken.
  assert(distinct(load(range(0, 16), 4, Exact, 20, 22)) ==
         (std::set<int64_t>{20, 21, 22}));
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

static std::set<int64_t> candidates(const FactoryConfig &Config, int Size,
                                    std::vector<int64_t> List) {
  std::vector<int64_t> Values =
      load(Config, Size, Exact, INT64_MIN, INT64_MAX, List.data(),
           int32_t(List.size()));
  assert(!Values.empty());
  return distinct(Values);
}

static void checkCandidates() {
  // Switch cases 3, 500 and 9000 with the default range: each case, and
  // values of the range that match none.
  std::set<int64_t> Cases = candidates(range(0, 16), 4, {3, 500, 9000});
  for (int64_t Case : {3, 500, 9000})
    assert(Cases.count(Case));
  unsigned Others = 0;
  for (int64_t V : Cases)
    if (V != 3 && V != 500 && V != 9000) {
      assert(V >= 0 && V <= 17);
      ++Others;
    }
  assert(Others > 0);
  // A candidate an i16 cannot hold never comes out, not even truncated.
  std::set<int64_t> Narrow = candidates(range(0, 16), 2, {3, 100000});
  assert(Narrow.count(3) && !Narrow.count(100000) &&
         !Narrow.count(int16_t(100000)));
  // A range of one candidate forces the value that matches none off it: up
  // through the run of candidates, or down at the top of what the access holds.
  assert(candidates(range(6, 6), 4, {5, 6, 7}) ==
         (std::set<int64_t>{5, 6, 7, 8}));
  assert(candidates(range(127, 127), 1, {-128, 127}) ==
         (std::set<int64_t>{-128, 127, 126}));
  assert(candidates(range(INT64_MAX, INT64_MAX), 8, {INT64_MIN, INT64_MAX}) ==
         (std::set<int64_t>{INT64_MIN, INT64_MAX, INT64_MAX - 1}));
  assert(candidates(range(-128, -128), 1, {-128, 127}) ==
         (std::set<int64_t>{-128, 127, -127}));
  // A range no value of the access fits: the candidates, and the value next to
  // the least of them, rather than an error.
  assert(candidates(range(500, 600), 1, {3, 100}) ==
         (std::set<int64_t>{3, 100, 4}));
  // No candidate the access holds: the range, as without a hint.
  for (int64_t V : candidates(range(0, 16), 1, {1000, 2000}))
    assert(V >= 0 && V <= 16);
  // The same seed and field give the same value; another seed others.
  std::vector<int64_t> List = {3, 500, 9000};
  auto Again = [&](uint64_t Seed) {
    return load(range(0, 16, Seed), 4, Exact, INT64_MIN, INT64_MAX,
                List.data(), 3);
  };
  assert(Again(5) == Again(5) && Again(5) != Again(6));
}

int main() {
  checkExactIntervals();
  checkCandidates();
}
