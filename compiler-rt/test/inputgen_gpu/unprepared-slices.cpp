// A GPU thread whose hardware IDs lie outside the factory's geometry prepares
// no slice. The host must then refuse the launch, in generate and in replay,
// instead of reading the empty slice as a result, and must leave files alone.
// The real runtime is compiled for host execution with only the hardware
// register reads substituted, for both targets.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.nvptx.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.nvptx.o -o %t.nvptx
// RUN: %t.nvptx %t.nvptx.record
// RUN: %inputgen-gpu-cc -std=c11 -D__AMDGCN__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.amdgpu.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.amdgpu.o -o %t.amdgpu
// RUN: %t.amdgpu %t.amdgpu.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

using namespace inputgen_gpu;

static unsigned Team, Thread;
extern "C" unsigned inputgen_test_team() { return Team; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

// Two teams of three threads: GPU thread I is thread I % 3 of team I / 3.
static const unsigned NumTeams = 2, NumThreads = 3, Total = 6;

enum class Wrong { ThreadID, TeamID };

static std::string invalid(unsigned I) {
  return "device GPU thread " + std::to_string(I) +
         " has an invalid factory slice";
}

static std::string contents(const std::string &Path) {
  std::ifstream In(Path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(In), {});
}

// Every thread runs, but the ones in Unprepared report hardware IDs outside the
// geometry: a thread ID or a team ID one past its extent. They get no slice and
// leave the factory's bytes as they were.
static void launch(Factory &F, const std::vector<unsigned> &Unprepared,
                   Wrong Kind) {
  for (unsigned I = 0; I < Total; ++I) {
    Team = I / NumThreads;
    Thread = I % NumThreads;
    bool Lost = false;
    for (unsigned U : Unprepared)
      Lost |= U == I;
    if (Lost) {
      (Kind == Wrong::ThreadID ? Thread : Team) =
          Kind == Wrong::ThreadID ? NumThreads : NumTeams;
      const auto Before = F.Bytes;
      assert(!__ig_prepare_thread(F.data(), 8));
      assert(F.Bytes == Before);
    } else {
      assert(__ig_prepare_thread(F.data(), 8));
      __ig_store_result(100 + I, 0, INPUTGEN_GPU_VALUE_INTEGER);
      assert(!__ig_error_pending());
    }
  }
}

static void expectInvalid(const Factory &F, unsigned I) {
  auto Results = inspectThreadResults(F);
  assert(!Results && Results.error().message() == invalid(I));
}

int main(int, char **Argv) {
  const std::string Base = Argv[1];
  const std::string Good = Base + ".good", Keep = Base + ".keep",
                    Absent = Base + ".absent";
  const FactoryConfig Config = {NumTeams, NumThreads, 64, 2, /*Seed=*/0};

  // A record of a launch in which every thread ran, to replay.
  {
    auto G = createGenerationFactory(Config);
    assert(G);
    Factory F = std::move(G).value();
    launch(F, {}, Wrong::ThreadID);
    assert(inspectThreadResults(F));
    assert(!writeGenerationRecord(Good, F));
  }
  const std::string Recorded = contents(Good);
  {
    std::ofstream(Keep, std::ios::binary) << "an older record";
  }

  // The first, a middle and the last thread, and the first of a second team,
  // for each kind of wrong ID. The lowest unprepared thread is the one named.
  struct Case {
    std::vector<unsigned> Lost;
    unsigned Reported;
  };
  const Case Cases[] = {{{0}, 0}, {{1}, 1},    {{3}, 3},
                        {{5}, 5}, {{4, 2}, 2}, {{5, 0}, 0}};
  for (Wrong Kind : {Wrong::ThreadID, Wrong::TeamID})
    for (const Case &C : Cases) {
      // Generate: the launch is refused, and neither an old file nor a
      // missing one changes.
      auto G = createGenerationFactory(Config);
      assert(G);
      Factory F = std::move(G).value();
      launch(F, C.Lost, Kind);
      expectInvalid(F, C.Reported);
      Error E = writeGenerationRecord(Keep, F);
      assert(E && E.message() == invalid(C.Reported));
      assert(contents(Keep) == "an older record");
      E = writeGenerationRecord(Absent, F);
      assert(E && E.message() == invalid(C.Reported));
      assert(!std::ifstream(Absent).good());

      // Replay of the good record: the same launch is refused, and the record
      // is untouched.
      auto R = createReplayFactory(Good);
      assert(R);
      Factory Replay = std::move(R).value();
      launch(Replay, C.Lost, Kind);
      expectInvalid(Replay, C.Reported);
      assert(contents(Good) == Recorded);
    }

  // With no wrong ID the same launches succeed in both modes.
  auto R = createReplayFactory(Good);
  assert(R);
  Factory Replay = std::move(R).value();
  launch(Replay, {}, Wrong::ThreadID);
  auto Results = inspectThreadResults(Replay);
  assert(Results && Results.value().size() == Total);
  for (unsigned I = 0; I < Total; ++I)
    assert(Results.value()[I].ResultBits[0] == 100 + I);
}
