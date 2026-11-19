// 128-bit integers (kind 7): a generated one is the integer the same field
// would get at 64 bits, sign-extended, and replay gives it back. Every object
// starts 16-byte aligned, so a 16-byte access at its start is accepted, and a
// kind-7 access of another size is a type error. A kind-7 result keeps both
// words.
//
// Halves (kind 6): a generated one is a finite multiple of 1/16 in the
// floating-point range, and every such half can come out, also above 128 where
// not every sixteenth is a half; a range holding none is a type error, and so
// is a kind-6 access of another size. Replay gives the value back.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <set>
#include <cstring>
#include <string>
#include <vector>

using namespace inputgen_gpu;

static unsigned Team, Thread;
extern "C" unsigned inputgen_test_team() { return Team; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

constexpr unsigned Fields = 16;

struct Wide {
  uint64_t Low, High;
  bool operator==(const Wide &Other) const {
    return Low == Other.Low && High == Other.High;
  }
};

static FactoryConfig config(int64_t Min, int64_t Max) {
  FactoryConfig Config;
  Config.Seed = 3;
  Config.IntMin = Min;
  Config.IntMax = Max;
  Config.ObjectBytes = Fields * 16;
  Config.ObjectsPerThread = 1;
  return Config;
}

static Factory make(const FactoryConfig &Config) {
  auto G = createGenerationFactory(Config);
  assert(G);
  return std::move(G).value();
}

static Wide readWide(void *P) {
  Wide W;
  std::memcpy(&W, P, 16);
  return W;
}

// The 128-bit integers read from the argument object's 16-byte fields.
static std::vector<Wide> generateWide(Factory &F) {
  Team = Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), Fields * 16));
  assert(A && (A - reinterpret_cast<char *>(F.data())) % 16 == 0);
  std::vector<Wide> Values;
  for (unsigned I = 0; I < Fields; ++I)
    Values.push_back(readWide(__ig_pre_load(A + I * 16, 0, 16, 16,
                                            INPUTGEN_GPU_VALUE_INTEGER128,
                                            INT64_MIN, INT64_MAX)));
  assert(!__ig_error_pending());
  return Values;
}

// The 64-bit integers the same fields get.
static std::vector<int64_t> generateNarrow(const FactoryConfig &Config) {
  Factory F = make(Config);
  Team = Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), Fields * 16));
  assert(A);
  std::vector<int64_t> Values;
  for (unsigned I = 0; I < Fields; ++I)
    Values.push_back(*static_cast<int64_t *>(__ig_pre_load(
        A + I * 16, 0, 8, 8, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX)));
  assert(!__ig_error_pending());
  return Values;
}

static void checkRange(int64_t Min, int64_t Max) {
  Factory F = make(config(Min, Max));
  std::vector<Wide> Values = generateWide(F);
  std::vector<int64_t> Narrow = generateNarrow(config(Min, Max));
  for (unsigned I = 0; I < Fields; ++I) {
    int64_t Low = int64_t(Values[I].Low);
    assert(Low >= Min && Low <= Max);
    assert(Values[I].High == (Low < 0 ? UINT64_MAX : 0));
    assert(Low == Narrow[I]);
  }
}

// The value of a half, decoded independently of the runtime, and whether it is
// finite.
static bool decodeHalf(uint16_t Bits, double &Value) {
  int Exponent = (Bits >> 10) & 0x1f;
  int Mantissa = Bits & 0x3ff;
  if (Exponent == 0x1f)
    return false;
  Value = Exponent ? std::ldexp(1024 + Mantissa, Exponent - 25)
                   : std::ldexp(Mantissa, -24);
  if (Bits & 0x8000)
    Value = -Value;
  return true;
}

constexpr unsigned HalfFields = 512;

// The halves read from the argument object's 2-byte fields with the given
// floating-point range, or nothing if a load is an error.
static std::vector<double> generateHalves(Factory &F, bool &Failed) {
  Team = Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), HalfFields * 2));
  assert(A);
  std::vector<double> Values;
  Failed = false;
  for (unsigned I = 0; I < HalfFields; ++I) {
    uint16_t Bits;
    // Read through what the callback gives only if it succeeded: a failed one
    // gives back its token.
    void *Checked = __ig_pre_load(A + I * 2, 0, 2, 2, INPUTGEN_GPU_VALUE_HALF,
                                  INT64_MIN, INT64_MAX);
    if (__ig_error_pending()) {
      Failed = true;
      return Values;
    }
    std::memcpy(&Bits, Checked, 2);
    double Value;
    assert(decodeHalf(Bits, Value));
    Values.push_back(Value);
  }
  return Values;
}

static Factory halfFactory(double Min, double Max) {
  FactoryConfig Config;
  Config.Seed = 11;
  Config.FloatMin = Min;
  Config.FloatMax = Max;
  Config.ObjectBytes = HalfFields * 2;
  Config.ObjectsPerThread = 1;
  return make(Config);
}

// The distinct halves generated in the range, each checked to be a multiple of
// 1/16 inside it.
static std::set<double> halvesIn(double Min, double Max) {
  Factory F = halfFactory(Min, Max);
  bool Failed;
  std::vector<double> Values = generateHalves(F, Failed);
  assert(!Failed);
  for (double Value : Values)
    assert(Value >= Min && Value <= Max && Value * 16 == std::floor(Value * 16));
  return std::set<double>(Values.begin(), Values.end());
}

static bool halfFails(double Min, double Max) {
  Factory F = halfFactory(Min, Max);
  bool Failed;
  generateHalves(F, Failed);
  if (!Failed)
    return false;
  auto Results = inspectThreadResults(F);
  assert(Results &&
         Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  return true;
}

static void checkHalves(char *RecordPath) {
  // The default range: sixteenths from -16 to 16, all exact, of both signs.
  std::set<double> Default = halvesIn(-16, 16);
  assert(*Default.begin() < 0 && *Default.rbegin() > 0 && Default.size() > 200);
  // Above 128 the step is 1/8, from 256 it is 1/4: only those come out, and
  // values near both ends of a wide range do.
  std::set<double> Wide = halvesIn(100, 300);
  for (double Value : Wide) {
    if (Value >= 256)
      assert(Value * 4 == std::floor(Value * 4));
    else if (Value >= 128)
      assert(Value * 8 == std::floor(Value * 8));
  }
  assert(*Wide.begin() < 110 && *Wide.rbegin() > 290);
  // A range across zero gives negative values too, and above 128 in magnitude.
  std::set<double> Across = halvesIn(-1000, 1000);
  assert(*Across.begin() < -500 && *Across.rbegin() > 500);
  // Single values: above 128, the largest finite half and its negative.
  assert(halvesIn(256, 256) == std::set<double>{256});
  assert(halvesIn(65504, 65504) == std::set<double>{65504});
  assert(halvesIn(-65504, -65504) == std::set<double>{-65504});
  assert(halvesIn(129, 129) == std::set<double>{129});
  // 128.0625 is a sixteenth but not a half; 128.125 is the only half here.
  assert(halvesIn(128.0625, 128.1875) == std::set<double>{128.125});
  // Ranges with sixteenths but no half, and beyond the largest half.
  assert(halfFails(128.03125, 128.09375));
  assert(halfFails(65520, 70000));
  assert(halfFails(-70000, -65520));
  // Ranges reaching past the largest half still give the ones in range.
  std::set<double> Top = halvesIn(65000, 100000);
  assert(*Top.rbegin() == 65504);

  // Replay gives back the recorded halves.
  {
    Factory F = halfFactory(-300, 300);
    bool Failed;
    std::vector<double> Values = generateHalves(F, Failed);
    assert(!Failed);
    assert(!writeGenerationRecord(RecordPath, F));
    auto R = createReplayFactory(RecordPath);
    assert(R);
    Factory Replay = std::move(R).value();
    assert(generateHalves(Replay, Failed) == Values && !Failed);
  }

  // Kind 6 is for 2-byte accesses only.
  for (int64_t Size : {1, 4, 8}) {
    Factory F = halfFactory(-16, 16);
    Team = Thread = 0;
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    __ig_pre_load(A, 0, Size, Size, INPUTGEN_GPU_VALUE_HALF, INT64_MIN,
                  INT64_MAX);
    auto Results = inspectThreadResults(F);
    assert(Results &&
           Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  }
}

int main(int, char **Argv) {
  checkHalves(Argv[1]);

  // The default range, a negative one, one across zero, and the extremes.
  checkRange(0, 16);
  checkRange(-1000, -3);
  checkRange(-5, 5);
  checkRange(INT64_MIN, INT64_MIN);
  checkRange(INT64_MAX, INT64_MAX);
  checkRange(INT64_MIN, INT64_MAX);
  {
    Factory F = make(config(-1000, -3));
    std::vector<Wide> Values = generateWide(F);
    bool Varied = false;
    for (const Wide &W : Values)
      Varied |= !(W == Values[0]);
    assert(Varied);
  }

  // Replay gives back the recorded value, in replay mode with no generation.
  {
    Factory F = make(config(-50, 50));
    std::vector<Wide> Values = generateWide(F);
    assert(!writeGenerationRecord(Argv[1], F));
    auto R = createReplayFactory(Argv[1]);
    assert(R);
    Factory Replay = std::move(R).value();
    assert(generateWide(Replay) == Values);
  }

  // Kind 7 is for 16-byte accesses only.
  for (int64_t Size : {1, 2, 4, 8}) {
    Factory F = make(config(0, 16));
    Team = Thread = 0;
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), Fields * 16));
    __ig_pre_load(A, 0, Size, Size, INPUTGEN_GPU_VALUE_INTEGER128, INT64_MIN,
                  INT64_MAX);
    auto Results = inspectThreadResults(F);
    assert(Results &&
           Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  }

  // Every object of every thread starts 16-byte aligned, for an odd and an
  // even number of relations, so a 16-byte access at align 16 is accepted; the
  // real address the callback gives is 16-byte aligned.
  for (uint32_t Slots : {3u, 4u}) {
    FactoryConfig Config = config(0, 16);
    Config.NumTeamsX = 2;
    Config.NumThreadsX = 3;
    Config.ObjectBytes = 48;
    Config.ObjectsPerThread = Slots;
    Factory F = make(Config);
    for (unsigned I = 0; I < 6; ++I) {
      Team = I / 3;
      Thread = I % 3;
      // Each object holds the integer at 0 and a pointer to the next at 16.
      char *Object = static_cast<char *>(__ig_prepare_thread(F.data(), 32));
      for (uint32_t J = 0; J < Slots; ++J) {
        char *Data = static_cast<char *>(
            __ig_pre_load(Object, 0, 16, 16, INPUTGEN_GPU_VALUE_INTEGER128,
                          INT64_MIN, INT64_MAX));
        assert(!__ig_error_pending());
        assert((Data - reinterpret_cast<char *>(F.data())) % 16 == 0);
        if (J + 1 == Slots)
          break;
        Object = *static_cast<char **>(
            __ig_pre_load(Object + 16, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER,
                          INT64_MIN, INT64_MAX));
        assert(Object && !__ig_error_pending());
      }
    }
    auto Results = inspectThreadResults(F);
    assert(Results);
    for (const ThreadResult &Result : Results.value())
      assert(!Result.ErrorCode && Result.Kind == ResultKind::None);
  }

  // A kind-7 result keeps both words, whatever they are.
  {
    Factory F = make(config(0, 16));
    Team = Thread = 0;
    assert(__ig_prepare_thread(F.data(), 16));
    __ig_store_result(0x0123456789abcdefULL, 0x8000000000000001ULL,
                      INPUTGEN_GPU_VALUE_INTEGER128);
    auto Results = inspectThreadResults(F);
    assert(Results && Results.value()[0].Kind == ResultKind::Integer128 &&
           Results.value()[0].ResultBits[0] == 0x0123456789abcdefULL &&
           Results.value()[0].ResultBits[1] == 0x8000000000000001ULL);
  }
}
