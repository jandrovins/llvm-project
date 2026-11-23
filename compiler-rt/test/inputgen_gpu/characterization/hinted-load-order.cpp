// Hinted generation depends on the seed, field and interval, rather than the
// order of disjoint reads or the thread: every thread shares the objects. Check complete records, then replay with
// different hints and generation options. No pass policy is pinned here.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <array>
#include <cassert>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace inputgen_gpu;

static unsigned Team, Thread;
extern "C" unsigned inputgen_test_team() { return Team; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

using Values = std::array<uint64_t, 12>;
using Launch = std::array<Values, 6>;

static Values readFields(Factory &F, unsigned Step, bool Replay) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 64));
  assert(A);
  char *P = *static_cast<char **>(__ig_pre_load(
      A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
  const int Sizes[] = {1, 2, 4, 8, 4, 8};
  const int Kinds[] = {1, 1, 1, 1, 2, 3};
  const int64_t Min[] = {3, -4, 7, 0, -2, 1};
  const int64_t Max[] = {5, 2, 7, 8, 0, 3};
  Values Result{};
  // 1 and 5 are both coprime to 12. Keep pointer allocation order fixed.
  for (unsigned Visit = 0; Visit < 24; ++Visit) {
    unsigned I = (Visit * Step) % 12;
    unsigned Type = I % 6;
    char *Address = (I < 6 ? A + 8 : P) + (I % 6) * 8;
    uint64_t Bits = 0;
    std::memcpy(&Bits,
                __ig_pre_load(Address, 0, Sizes[Type], Sizes[Type], Kinds[Type],
                              Replay ? 1000 : Min[Type],
                              Replay ? 1000 : Max[Type]),
                Sizes[Type]);
    if (Visit < 12)
      Result[I] = Bits;
    else
      assert(Result[I] == Bits);
  }
  assert(!__ig_error_pending());
  return Result;
}

static Launch run(Factory &F, unsigned Step, bool Replay = false) {
  Launch Result;
  for (unsigned I = 0; I < 6; ++I) {
    unsigned Index = (I * Step) % 6;
    Team = Index / 3;
    Thread = Index % 3;
    Result[Index] = readFields(F, Step, Replay);
  }
  return Result;
}

static std::string bytes(const std::string &Path) {
  std::ifstream In(Path, std::ios::binary);
  assert(In);
  return {std::istreambuf_iterator<char>(In), {}};
}

int main(int, char **Argv) {
  for (uint64_t Seed : {uint64_t(0), uint64_t(7), UINT64_MAX}) {
    FactoryConfig Config{2, 3, 128, 2, Seed, -10, 20, -4, 4};
    auto G = createGenerationFactory(Config);
    assert(G);
    Factory First = std::move(G).value();
    Launch Expected = run(First, 1);
    assert(!writeGenerationRecord(Argv[1], First));

    G = createGenerationFactory(Config);
    assert(G);
    Factory Second = std::move(G).value();
    assert(run(Second, 5) == Expected);
    std::string Other = std::string(Argv[1]) + ".other";
    assert(!writeGenerationRecord(Other, Second));
    assert(bytes(Argv[1]) == bytes(Other));

    auto R = createReplayFactory(Argv[1]);
    assert(R);
    Factory Replay = std::move(R).value();
    // If replay accidentally generates, these singleton ranges and hints
    // cannot reproduce the recorded values, including the [7, 7] field.
    auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(Replay.data());
    Header->Seed = Seed + 123;
    Header->IntMin = Header->IntMax = 1000;
    Header->FloatMin = Header->FloatMax = 1000;
    assert(run(Replay, 5, true) == Expected);

    // Hinted and unhinted fields use the same seed in every thread: thread 5
    // reads what the only thread of a one-thread launch reads.
    for (unsigned I = 1; I < 6; ++I)
      assert(Expected[I] == Expected[0]);
    auto One = createGenerationFactory({1, 1, 128, 2, Seed, -10, 20, -4, 4});
    assert(One);
    Factory Last = std::move(One).value();
    Team = Thread = 0;
    assert(readFields(Last, 5, false) == Expected[5]);
  }
}
