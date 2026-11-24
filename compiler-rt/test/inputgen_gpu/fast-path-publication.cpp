// A first touch publishes its bytes in three steps under the launch lock: data
// and saved input, then (for a pointer field) the target's Live, then the marks.
// A reader without the lock must not see a byte decided before its data is in
// place. The test holds a writer at each step with the runtime's test hooks, and
// a reader on the same bytes either waits for the lock (the marks are not
// published) or finishes while the writer still holds it (they are), with the
// right value. Both threads start before the writer touches the object, and the
// test publishes nothing itself between the writer's data and the reader's call:
// the only ordering between them is the runtime's. A reader that finishes early
// on unpublished bytes, or waits on published ones, fails the test; on a runtime
// where every access takes the lock, the "finishes while the writer holds the
// lock" cases time out.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -DINPUTGEN_GPU_TEST_HOOKS -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -pthread -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "Inputs/launch.h"
#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

// The writer stops at hook point Window until Release is set.
static thread_local bool IsWriter;
static std::atomic<int> Window{-1};
static std::atomic<int> Held{0}, Release{0};
extern "C" void inputgen_test_hook(int Point) {
  if (!IsWriter || Point != Window.load(std::memory_order_relaxed))
    return;
  Held.store(1);
  while (!Release.load())
    std::this_thread::yield();
}

static void check(bool Ok, const char *What) {
  if (Ok)
    return;
  std::fprintf(stderr, "FAILED: %s\n", What);
  Release.store(1);
  std::_Exit(1);
}

static bool waitFor(std::atomic<int> &Flag, int Milliseconds) {
  auto End = std::chrono::steady_clock::now() +
             std::chrono::milliseconds(Milliseconds);
  while (!Flag.load()) {
    if (std::chrono::steady_clock::now() > End)
      return false;
    std::this_thread::yield();
  }
  return true;
}

static uint64_t loadBytes(char *P, unsigned Size) {
  uint64_t Value = 0;
  std::memcpy(&Value,
              __ig_pre_load(P, 0, Size, 1, INPUTGEN_GPU_VALUE_INTEGER,
                            INT64_MIN, INT64_MAX),
              Size);
  return Value;
}

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

enum Shape { Scalar, Partial, Pointer };

// The writer first-touches (Scalar: 4 bytes at A + 8; Partial: the same 4
// bytes, then the reader reads 8; Pointer: the field at A, then the reader
// follows the token to a decided scalar). Returns after both threads finished.
static void window(Factory &F, Shape S, int Point, bool ReaderWaits) {
  Window.store(Point);
  Held.store(0);
  Release.store(0);
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  Thread = 1;
  __ig_prepare_thread(F.data(), 16);
  uint64_t WriterValue = 0, ReaderValue = 0;
  std::atomic<int> ReaderStarted{0}, ReaderDone{0}, WriterDone{0};
  std::thread Writer([&] {
    Thread = 0;
    IsWriter = true;
    if (S == Pointer)
      WriterValue = loadBytes(loadPointer(A), 4);
    else
      WriterValue = loadBytes(A + 8, 4);
    WriterDone.store(1);
  });
  std::thread Reader([&] {
    Thread = 1;
    if (!waitFor(Held, 3000))
      return;
    ReaderStarted.store(1);
    if (S == Pointer)
      ReaderValue = loadBytes(loadPointer(A), 4);
    else if (S == Partial)
      ReaderValue = loadBytes(A + 8, 8);
    else
      ReaderValue = loadBytes(A + 8, 4);
    ReaderDone.store(1);
  });
  check(waitFor(Held, 3000), "the writer reached the hook point");
  check(waitFor(ReaderStarted, 3000), "the reader started");
  if (ReaderWaits) {
    // The marks are not published: the reader must still be waiting.
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    check(!ReaderDone.load(), "a reader finished on bytes not yet published");
  } else {
    // The marks are published: the reader finishes while the writer holds the
    // lock, without taking it.
    check(waitFor(ReaderDone, 5000),
          "a reader on published bytes finished without the lock");
  }
  Release.store(1);
  Writer.join();
  Reader.join();
  check(ReaderDone.load() && WriterDone.load(), "both finished");
  check((ReaderValue & 0xffffffffull) == WriterValue,
        "the reader read the value the writer drew");
  check(!__ig_error_pending(), "no error");
  Window.store(-1);
}

int main(int, char **Argv) {
  for (int Point : {0, 2}) {
    auto G = createGenerationFactory({1, 2, 64, 4, /*Seed=*/1});
    check(!!G, "factory");
    Factory F = std::move(G).value();
    window(F, Scalar, Point, /*ReaderWaits=*/Point != 2);
  }
  // A read that reaches past the writer's bytes to an unseen one needs the lock
  // even after the writer's marks are published, and keeps the writer's bytes.
  for (int Point : {0, 2}) {
    auto G = createGenerationFactory({1, 2, 64, 4, /*Seed=*/2});
    check(!!G, "factory");
    Factory F = std::move(G).value();
    window(F, Partial, Point, /*ReaderWaits=*/true);
  }
  // A pointer field, in a checked replay whose record holds the target's scalar
  // as decided: a reader that sees the field decided follows the token to a
  // decided scalar without the lock.
  {
    auto G = createGenerationFactory({1, 2, 64, 4, /*Seed=*/3});
    check(!!G, "factory");
    Factory F = std::move(G).value();
    Thread = 0;
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    Thread = 1;
    __ig_prepare_thread(F.data(), 16);
    Thread = 0;
    loadBytes(loadPointer(A), 4);
    check(!writeGenerationRecord(Argv[1], F), "record");
  }
  for (int Point : {0, 1, 2}) {
    auto R = createReplayFactory(Argv[1]);
    check(!!R, "replay factory");
    Factory Replay = std::move(R).value();
    window(Replay, Pointer, Point, /*ReaderWaits=*/Point != 2);
  }
  return 0;
}
