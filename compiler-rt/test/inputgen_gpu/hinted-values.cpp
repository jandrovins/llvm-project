// A load's hint, HintMin to HintMax, narrows the values generated for it to
// the part of the range inside the hint, if that part has a value, and changes
// nothing otherwise. Only generation reads hints: bytes already known, from an
// earlier read, a store or the record, keep their value whatever the hint.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <set>
#include <string>
#include <vector>

using namespace inputgen_gpu;

constexpr unsigned Fields = 64;
constexpr uint64_t ObjectBytes = Fields * 8;
constexpr int64_t NoMin = INT64_MIN, NoMax = INT64_MAX;

static Factory makeFactory(FactoryConfig Config) {
  Config.ObjectBytes = ObjectBytes;
  Config.ObjectsPerThread = 1;
  auto G = createGenerationFactory(Config);
  assert(G);
  return std::move(G).value();
}

static char *prepare(Factory &F) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), ObjectBytes));
  assert(A);
  return A;
}

// The integers read from each field of Size bytes with the given hint, as
// signed integers of that size.
static std::vector<int64_t> ints(FactoryConfig Config, int Size,
                                 int64_t HintMin, int64_t HintMax) {
  Factory F = makeFactory(Config);
  char *A = prepare(F);
  std::vector<int64_t> Values;
  for (unsigned I = 0; I < Fields; ++I) {
    void *P = __ig_pre_load(A + I * 8, 0, Size, Size,
                            INPUTGEN_GPU_VALUE_INTEGER, HintMin, HintMax);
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

// The floating-point values read from each field with the given kind and hint.
static std::vector<double> floats(FactoryConfig Config, int Kind,
                                  int64_t HintMin, int64_t HintMax) {
  Factory F = makeFactory(Config);
  char *A = prepare(F);
  std::vector<double> Values;
  for (unsigned I = 0; I < Fields; ++I) {
    int Size = Kind == INPUTGEN_GPU_VALUE_FLOAT ? 4 : 8;
    void *P = __ig_pre_load(A + I * 8, 0, Size, Size, Kind, HintMin, HintMax);
    Values.push_back(Kind == INPUTGEN_GPU_VALUE_FLOAT
                         ? *static_cast<float *>(P)
                         : *static_cast<double *>(P));
  }
  assert(!__ig_error_pending());
  return Values;
}

template <class T>
static void checkInts(const T &Values, int64_t Min, int64_t Max) {
  std::set<int64_t> Seen;
  for (int64_t V : Values) {
    assert(V >= Min && V <= Max);
    Seen.insert(V);
  }
  // The seed still picks among the values, unless there is only one.
  assert(Min == Max || Seen.size() > 1);
}

static void checkFloats(const std::vector<double> &Values, double Min,
                        double Max) {
  std::set<double> Seen;
  for (double V : Values) {
    assert(std::isfinite(V) && V >= Min && V <= Max);
    assert(V * 16 == std::floor(V * 16));
    Seen.insert(V);
  }
  assert(Min == Max || Seen.size() > 1);
}

static void integers() {
  FactoryConfig Default;
  std::vector<int64_t> Plain = ints(Default, 8, NoMin, NoMax);
  checkInts(Plain, 0, 16);
  // No hint leaves today's values: seed 0 gives the field at 0 the value 5.
  assert(Plain[0] == 5);
  // A hint holding the whole range, one with no value in it and one with
  // HintMin above HintMax all leave the values unchanged.
  assert(ints(Default, 8, -100, 100) == Plain);
  assert(ints(Default, 8, 0, 16) == Plain);
  assert(ints(Default, 8, 17, 1000) == Plain);
  assert(ints(Default, 8, NoMin, -1) == Plain);
  assert(ints(Default, 8, 5, 4) == Plain);
  assert(ints(Default, 8, NoMax, NoMin) == Plain);
  for (int Size : {1, 2, 4, 8}) {
    checkInts(ints(Default, Size, 3, 5), 3, 5);
    checkInts(ints(Default, Size, 7, 7), 7, 7);
    // A hint partly outside the range keeps its part inside.
    checkInts(ints(Default, Size, -4, 2), 0, 2);
    checkInts(ints(Default, Size, 14, 40), 14, 16);
  }

  FactoryConfig Custom;
  Custom.IntMin = -10;
  Custom.IntMax = 100;
  checkInts(ints(Custom, 8, 50, 200), 50, 100);
  checkInts(ints(Custom, 8, -20, -5), -10, -5);
  checkInts(ints(Custom, 4, 0, 8), 0, 8);

  // The access size clamps the range before the hint narrows it.
  FactoryConfig Wide;
  Wide.IntMin = 0;
  Wide.IntMax = 1000;
  checkInts(ints(Wide, 1, 100, 300), 100, 127);
  checkInts(ints(Wide, 2, 100, 300), 100, 300);
  // A hint past what a byte holds falls back to the clamped range.
  checkInts(ints(Wide, 1, 200, 300), 0, 127);

  // Integer extremes.
  FactoryConfig All;
  All.IntMin = INT64_MIN;
  All.IntMax = INT64_MAX;
  checkInts(ints(All, 8, NoMax - 1, NoMax), NoMax - 1, NoMax);
  checkInts(ints(All, 8, NoMin, NoMin), NoMin, NoMin);
  checkInts(ints(All, 8, NoMin, NoMin + 1), NoMin, NoMin + 1);
  checkInts(ints(All, 1, INT8_MAX - 1, NoMax), INT8_MAX - 1, INT8_MAX);
  checkInts(ints(All, 1, NoMin, INT8_MIN), INT8_MIN, INT8_MIN);
  checkInts(ints(All, 2, INT16_MIN, INT16_MIN + 1), INT16_MIN, INT16_MIN + 1);
  checkInts(ints(All, 4, INT32_MAX - 1, INT32_MAX), INT32_MAX - 1, INT32_MAX);
  assert(ints(All, 8, NoMin, NoMax) == ints(All, 8, NoMax, NoMin));
}

static void floatingPoint() {
  FactoryConfig Default;
  for (int Kind : {INPUTGEN_GPU_VALUE_FLOAT, INPUTGEN_GPU_VALUE_DOUBLE}) {
    std::vector<double> Plain = floats(Default, Kind, NoMin, NoMax);
    checkFloats(Plain, -16, 16);
    assert(floats(Default, Kind, -16, 16) == Plain);
    assert(floats(Default, Kind, 17, 30) == Plain);
    // Hints far outside the range fall back too.
    assert(floats(Default, Kind, NoMax, NoMax) == Plain);
    assert(floats(Default, Kind, NoMin, NoMin) == Plain);
    assert(floats(Default, Kind, NoMax - 1, NoMax) == Plain);
    assert(floats(Default, Kind, NoMin, NoMin + 1) == Plain);
    assert(floats(Default, Kind, 1, 0) == Plain);
    // The sign of a value that becomes an index.
    checkFloats(floats(Default, Kind, 0, NoMax), 0, 16);
    checkFloats(floats(Default, Kind, NoMin, -1), -16, -1);
    checkFloats(floats(Default, Kind, -3, -3), -3, -3);
    checkFloats(floats(Default, Kind, 2, 3), 2, 3);

    // Fractional range endpoints: the hint keeps to the sixteenths inside
    // both.
    FactoryConfig Fraction;
    Fraction.FloatMin = -0.5;
    Fraction.FloatMax = 0.3;
    checkFloats(floats(Fraction, Kind, 0, NoMax), 0, 0.25);
    checkFloats(floats(Fraction, Kind, 0, 0), 0, 0);
    // No sixteenth from 0.1 to 0.2 is an integer, so the hint falls back.
    Fraction.FloatMin = 0.1;
    Fraction.FloatMax = 0.9;
    std::vector<double> Inside = floats(Fraction, Kind, NoMin, NoMax);
    checkFloats(Inside, 0.125, 0.875);
    assert(floats(Fraction, Kind, 0, 0) == Inside);
    assert(floats(Fraction, Kind, 1, 1) == Inside);

    // Extreme range endpoints.
    FactoryConfig Extreme;
    Extreme.FloatMin = -1048576;
    Extreme.FloatMax = 1048576;
    checkFloats(floats(Extreme, Kind, 1048575, NoMax), 1048575, 1048576);
    checkFloats(floats(Extreme, Kind, NoMin, -1048576), -1048576, -1048576);
  }
}

// These read and write only through what a successful callback gives, as the
// instrumented program does; a failed one gives back its token.
static int64_t read8(char *P, int64_t HintMin, int64_t HintMax) {
  int64_t V = 0;
  void *Checked =
      __ig_pre_load(P, 0, 8, 8, INPUTGEN_GPU_VALUE_INTEGER, HintMin, HintMax);
  if (!__ig_error_pending())
    std::memcpy(&V, Checked, 8);
  return V;
}

static void readBytes(char *P, unsigned Size, int64_t HintMin, int64_t HintMax,
                      unsigned char *Out) {
  void *Checked = __ig_pre_load(P, 0, Size, 1, INPUTGEN_GPU_VALUE_INTEGER,
                                HintMin, HintMax);
  if (!__ig_error_pending())
    std::memcpy(Out, Checked, Size);
}

static void writeByte(char *P, unsigned char Value) {
  void *Checked = __ig_pre_store(P, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER);
  if (!__ig_error_pending())
    *static_cast<unsigned char *>(Checked) = Value;
}

// Object 0's data, by its real address, for looking at its bytes.
static char *data(Factory &F) {
  return objectData(F.data(), 0, 0);
}

static void checkMasks(Factory &F, std::vector<char> Expected) {
  for (unsigned I = 0; I < Expected.size(); ++I)
    assert(data(F)[maskDistance(F.data()) + I] == Expected[I]);
}

static Factory replay(const Factory &F, const std::string &Path) {
  assert(!writeGenerationRecord(Path, F));
  auto R = createReplayFactory(Path);
  assert(R);
  return std::move(R).value();
}

// The first site to touch a field decides it, and hints never change a known
// byte, in generation or in replay.
static void firstTouch(const std::string &Path) {
  FactoryConfig Config;
  Factory F = makeFactory(Config);
  char *A = prepare(F);
  assert(read8(A, 9, 9) == 9);
  assert(read8(A, 3, 3) == 9);
  assert(read8(A, NoMin, NoMax) == 9);
  assert(read8(A + 8, 3, 3) == 3);
  assert(read8(A + 8, 9, 9) == 3);
  assert(!__ig_error_pending());

  // Replay reads the record whatever the hints say.
  Factory R = replay(F, Path);
  char *B = prepare(R);
  assert(read8(B, 1, 1) == 9);
  assert(read8(B + 8, 16, 16) == 3);
  (void)read8(B + 16, 16, 16);
  auto Results = inspectThreadResults(R);
  // B + 16 was never read in generation, so replay reports a mismatch.
  assert(Results &&
         Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
}

// A two-byte read at A + 2 hinted [7, 7], then a four-byte read at A hinted
// [1, 1]: the first read decides bytes 2 and 3, the second only bytes 0 and 1.
static void overlapTrace(char *A, bool Store, int64_t First, int64_t Second) {
  unsigned char Seen[4];
  readBytes(A + 2, 2, First, First, Seen);
  assert(Seen[0] == 7 && Seen[1] == 0);
  if (Store)
    writeByte(A + 1, 0x55);
  readBytes(A, 4, Second, Second, Seen);
  const unsigned char Read[] = {1, 0, 7, 0};
  const unsigned char Stored[] = {1, 0x55, 7, 0};
  assert(std::memcmp(Seen, Store ? Stored : Read, 4) == 0);
  assert(!__ig_error_pending());
}

static void overlaps(const std::string &Path) {
  const char In = INPUTGEN_GPU_BYTE_INPUT, Out = INPUTGEN_GPU_BYTE_NOT_INPUT,
             Unseen = INPUTGEN_GPU_BYTE_UNSEEN;
  for (bool Store : {false, true}) {
    FactoryConfig Config;
    Factory F = makeFactory(Config);
    char *A = prepare(F);
    overlapTrace(A, Store, 7, 1);
    checkMasks(F, {In, Store ? Out : In, In, In});
    // Input bytes are what the record keeps.
    assert(data(F)[2 * maskDistance(F.data())] == 1 &&
           data(F)[2 * maskDistance(F.data()) + 2] == 7);

    // Replay with conflicting hints reads the same bytes from the record.
    Factory R = replay(F, Path + (Store ? ".store" : ".read"));
    char *B = prepare(R);
    // The record holds input bytes only; the store supplies byte 1 again.
    checkMasks(R, {In, Store ? Unseen : In, In, In});
    unsigned char Seen[4];
    if (Store)
      writeByte(B + 1, 0x55);
    readBytes(B, 4, 12, 12, Seen);
    const unsigned char Read[] = {1, 0, 7, 0};
    const unsigned char Stored[] = {1, 0x55, 7, 0};
    assert(std::memcmp(Seen, Store ? Stored : Read, 4) == 0);
    readBytes(B + 2, 2, 3, 3, Seen);
    assert(Seen[0] == 7 && Seen[1] == 0);
    assert(!__ig_error_pending());
  }
}

constexpr int Ascending =
    INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_ASCENDING;

// Element I of an array of Size-byte integers at the start of the argument
// object, read with the ascending kind or a plain one.
static int64_t element(char *A, unsigned I, int Size, int Kind, int64_t HintMin,
                       int64_t HintMax) {
  void *P = __ig_pre_load(A + I * Size, 0, Size, Size, Kind, HintMin, HintMax);
  if (Size == 1)
    return *static_cast<int8_t *>(P);
  if (Size == 2)
    return *static_cast<int16_t *>(P);
  if (Size == 4)
    return *static_cast<int32_t *>(P);
  return *static_cast<int64_t *>(P);
}

// The first Count elements read with the ascending kind, in the given order
// of element numbers.
static std::vector<int64_t> ascending(FactoryConfig Config, int Size,
                                      int64_t HintMin, int64_t HintMax,
                                      const std::vector<unsigned> &Order) {
  Factory F = makeFactory(Config);
  char *A = prepare(F);
  std::vector<int64_t> Values(Order.size());
  for (unsigned I : Order)
    Values[I] = element(A, I, Size, Ascending, HintMin, HintMax);
  assert(!__ig_error_pending());
  return Values;
}

// Ascending arrays: nondecreasing, inside the range clamped to the access,
// independent of the order of the loads, and from each seed a different one.
static void ascendingArrays(const std::string &Path) {
  std::vector<unsigned> Forward, Backward, Shuffled;
  for (unsigned I = 0; I < Fields; ++I) {
    Forward.push_back(I);
    Backward.push_back(Fields - 1 - I);
    Shuffled.push_back((I * 37) % Fields);
  }
  FactoryConfig Default, Custom, All, Narrow;
  Custom.IntMin = -10;
  Custom.IntMax = 100;
  All.IntMin = INT64_MIN;
  All.IntMax = INT64_MAX;
  Narrow.IntMin = Narrow.IntMax = 5;
  for (FactoryConfig Config : {Default, Custom, All, Narrow})
    for (int Size : {1, 2, 4, 8})
      for (auto [HintMin, HintMax] : {std::pair<int64_t, int64_t>{1, 8},
                                      {0, 8},
                                      {1, 1},
                                      {NoMin, NoMax},
                                      {5, 4},
                                      {200, 300}}) {
        std::vector<int64_t> Values =
            ascending(Config, Size, HintMin, HintMax, Forward);
        assert(ascending(Config, Size, HintMin, HintMax, Backward) == Values);
        assert(ascending(Config, Size, HintMin, HintMax, Shuffled) == Values);
        int64_t Limit =
            Size == 8 ? INT64_MAX : (int64_t(1) << (8 * Size - 1)) - 1;
        int64_t Low =
            std::max(Config.IntMin, Size == 8 ? INT64_MIN : -Limit - 1);
        int64_t High = std::min(Config.IntMax, Limit);
        for (unsigned I = 0; I < Fields; ++I) {
          assert(Values[I] >= Low && Values[I] <= High);
          assert(I == 0 || Values[I - 1] <= Values[I]);
        }
      }

  // With the defaults, steps of 1 or 2 rise from 1: most consecutive pairs
  // differ, so most rows of a CSR matrix have nonzeros.
  std::vector<int64_t> Rows = ascending(Default, 4, 1, 8, Forward);
  assert(Rows[0] >= 1 && Rows[0] <= 2);
  unsigned Rising = 0;
  for (unsigned I = 0; I + 1 < 12; ++I)
    Rising += Rows[I] < Rows[I + 1];
  assert(Rising >= 6);
  Default.Seed = 1;
  assert(ascending(Default, 4, 1, 8, Forward) != Rows);
  Default.Seed = 0;

  // Elements first read by a plain load get ordinary values; those first
  // read with the ascending kind still ascend among themselves.
  Factory F = makeFactory(Default);
  char *A = prepare(F);
  for (unsigned I = 1; I < Fields; I += 2)
    (void)element(A, I, 4, INPUTGEN_GPU_VALUE_INTEGER, 1, 8);
  std::vector<int64_t> Even;
  for (unsigned I = 0; I < Fields; I += 2)
    Even.push_back(element(A, I, 4, Ascending, 1, 8));
  for (unsigned I = 1; I < Even.size(); ++I)
    assert(Even[I - 1] <= Even[I]);
  // A later ascending read of a field already read keeps its value.
  assert(element(A, 1, 4, Ascending, 1, 8) ==
         element(A, 1, 4, INPUTGEN_GPU_VALUE_INTEGER, NoMin, NoMax));
  assert(!__ig_error_pending());

  // Replay reads the record, whatever the kind and hint.
  Factory R = replay(F, Path + ".ascending");
  char *B = prepare(R);
  for (unsigned I = 0, J = 0; I < Fields; I += 2, ++J)
    assert(element(B, I, 4, INPUTGEN_GPU_VALUE_INTEGER, 9, 9) == Even[J]);
  assert(!__ig_error_pending());

  // The flag belongs on integers only.
  for (int Kind :
       {int(INPUTGEN_GPU_VALUE_FLOAT | INPUTGEN_GPU_VALUE_ASCENDING),
        int(INPUTGEN_GPU_VALUE_ASCENDING),
        int(INPUTGEN_GPU_VALUE_POINTER | INPUTGEN_GPU_VALUE_ASCENDING)}) {
    Factory G = makeFactory(Default);
    char *C = prepare(G);
    (void)__ig_pre_load(C, 0, 4, 4, Kind, 1, 8);
    auto Results = inspectThreadResults(G);
    assert(Results &&
           Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  }
}

int main(int, char **Argv) {
  integers();
  floatingPoint();
  firstTouch(Argv[1]);
  overlaps(Argv[1]);
  ascendingArrays(Argv[1]);
}
