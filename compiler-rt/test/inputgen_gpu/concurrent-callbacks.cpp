// The runtime under real concurrency: eight host threads, each with its own
// hardware IDs, run the callbacks of one launch at once, 1000 launches. They
// all first-touch one pointer field and one scalar: every thread gets the same
// token and the same value, the launch one object for the field, and the
// record replays. A store that touches a byte first gives it 0 before the
// callback returns, so a thread reading it between another's store callback
// and that store reads 0, the value the record keeps for it.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -pthread -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <atomic>
#include <cassert>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static constexpr unsigned Threads = 8;

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

static uint32_t loadWord(char *P) {
  uint32_t Value;
  std::memcpy(&Value,
              __ig_pre_load(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                            INT64_MAX),
              4);
  return Value;
}

struct Seen {
  char *Object;
  uint32_t Value;
};

// Every thread starts the launch, then all of them race to the same first
// touches; each then writes its own word.
static std::vector<Seen> race(Factory &F) {
  std::vector<Seen> Result(Threads);
  std::atomic<unsigned> Ready{0};
  std::vector<std::thread> Workers;
  for (unsigned I = 0; I < Threads; ++I)
    Workers.emplace_back([&, I] {
      Thread = I;
      char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
      assert(A);
      ++Ready;
      while (Ready.load() < Threads)
        ;
      char *O = loadPointer(A);
      Result[I] = {O, loadWord(O)};
      uint32_t Mine = 100 + I;
      std::memcpy(__ig_pre_store(O + 8 + 4 * I, 0, 4, 4,
                                 INPUTGEN_GPU_VALUE_INTEGER),
                  &Mine, 4);
    });
  for (std::thread &W : Workers)
    W.join();
  return Result;
}

int main(int, char **Argv) {
  for (unsigned Round = 0; Round < 1000; ++Round) {
    auto G = createGenerationFactory({1, Threads, 64, 4, /*Seed=*/Round});
    assert(G);
    Factory F = std::move(G).value();
    std::vector<Seen> Result = race(F);
    for (const Seen &S : Result)
      assert(S.Object == Result[0].Object && S.Value == Result[0].Value);
    assert(launchError(F) == 0 && objectCount(F) == 2 &&
           launchState(F)->Lock == 0);
    if (Round)
      continue;
    // The record replays: every thread reads the recorded value and its own
    // word, which it wrote first.
    assert(!writeGenerationRecord(Argv[1], F));
    auto R = createReplayFactory(Argv[1]);
    assert(R);
    Factory Replay = std::move(R).value();
    for (unsigned I = 0; I < Threads; ++I) {
      Thread = I;
      char *A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
      char *O = loadPointer(A);
      assert(loadWord(O) == Result[0].Value && loadWord(O + 8 + 4 * I) == 0);
      assert(!__ig_error_pending());
    }
  }

  // Thread 0's store callback, then thread 1's load, then thread 0's store:
  // the load reads 0, which both replays start with.
  auto G = createGenerationFactory({1, 2, 64, 4, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *O = loadPointer(A);
  void *Pending =
      __ig_pre_store(O + 16, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
  Thread = 1;
  __ig_prepare_thread(F.data(), 16);
  assert(loadWord(O + 16) == 0);
  uint32_t Stored = 7;
  std::memcpy(Pending, &Stored, 4);
  Thread = 0;
  assert(loadWord(O + 16) == 7 && !__ig_error_pending());
  std::string Name = std::string(Argv[1]) + ".interrupted";
  assert(!writeGenerationRecord(Name, F));
  auto R = createReplayFactory(Name);
  assert(R);
  Factory Replay = std::move(R).value();
  Thread = 1;
  A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  Thread = 0;
  __ig_prepare_thread(Replay.data(), 16);
  Thread = 1;
  assert(loadWord(loadPointer(A) + 16) == 0 && !__ig_error_pending());
}
