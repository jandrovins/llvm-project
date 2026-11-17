// 128-bit integers (kind 7): a generated one is the integer the same field
// would get at 64 bits, sign-extended, and replay gives it back. Every object
// starts 16-byte aligned, so a 16-byte access at its start is accepted, and a
// kind-7 access of another size is a type error. A kind-7 result keeps both
// words.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>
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

int main(int, char **Argv) {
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
  // even number of relations, so a 16-byte access at align 16 is accepted.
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
        assert((Object - reinterpret_cast<char *>(F.data())) % 16 == 0);
        __ig_pre_load(Object, 0, 16, 16, INPUTGEN_GPU_VALUE_INTEGER128,
                      INT64_MIN, INT64_MAX);
        assert(!__ig_error_pending());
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
