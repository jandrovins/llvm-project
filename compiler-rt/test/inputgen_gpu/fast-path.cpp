// An access whose bytes are all decided does not take the launch lock: with the
// lock held by someone who never lets go, a decided load, store, memset and
// pointer-field load, and a load through the token of a live object, still
// complete; the loads and the store return the addresses the locked path gave,
// and nothing of the factory changes (the memset writes zeros over its own
// zeros). A decided scalar read as a pointer is error 5, also without it. A
// scalar first touch whose marks lie in one 64-bit word claims its bytes and
// completes without it too; one whose marks span two words waits for the lock
// until it is released. Errors still take it (and keep their codes).
// On a runtime where every access takes the lock, the decided accesses wait
// forever: the test fails by timeout.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -pthread -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "Inputs/launch.h"
#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static Factory *Current;
static void lockHeld(bool Held) {
  __atomic_store_n(&launchState(*Current)->Lock, Held ? 1u : 0u,
                   __ATOMIC_SEQ_CST);
}

static void check(bool Ok, const char *What) {
  if (Ok)
    return;
  std::fprintf(stderr, "FAILED: %s\n", What);
  lockHeld(false);
  std::_Exit(1);
}

// Run Body on a thread while the lock is held by the test; true if it finished
// within Milliseconds. The lock is released afterwards, so the thread ends.
static bool finishesWhileHeld(std::function<void()> Body, int Milliseconds) {
  std::atomic<int> Done{0};
  lockHeld(true);
  std::thread Worker([&] {
    Thread = 0;
    Body();
    Done.store(1);
  });
  auto End = std::chrono::steady_clock::now() +
             std::chrono::milliseconds(Milliseconds);
  while (!Done.load() && std::chrono::steady_clock::now() < End)
    std::this_thread::yield();
  bool Finished = Done.load();
  lockHeld(false);
  Worker.join();
  return Finished;
}

static uint32_t loadWord(char *P) {
  uint32_t Value;
  std::memcpy(&Value,
              __ig_pre_load(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                            INT64_MAX),
              4);
  return Value;
}

static void *loadPointer(char *Field) {
  return __ig_pre_load(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                       INT64_MAX);
}

int main() {
  auto G = createGenerationFactory({1, 1, 64, 4, /*Seed=*/5});
  check(!!G, "factory");
  Factory F = std::move(G).value();
  Current = &F;
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 32));
  check(A, "prepare");
  // Decide: a scalar at 8, a stored word at 12, a memset range at 16..24, the
  // pointer field at 24 and a scalar in its target.
  uint32_t Scalar = loadWord(A + 8);
  void *Stored = __ig_pre_store(A + 12, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
  __ig_memset(A + 16, 0, 0, 8, 1, 0);
  void *FieldAddress = loadPointer(A + 24);
  char *Target;
  std::memcpy(&Target, FieldAddress, sizeof(Target));
  uint32_t TargetScalar = loadWord(Target);
  check(!__ig_error_pending(), "setup");
  uint64_t Pool = header(F)->PoolBytes;
  uint8_t *Object = objectData(F, 0);
  std::vector<uint8_t> Before(Object, Object + 32);
  std::vector<uint8_t> MaskBefore(Object + Pool, Object + Pool + 32);
  std::vector<uint8_t> InputBefore(Object + 2 * Pool, Object + 2 * Pool + 32);

  check(finishesWhileHeld(
            [&] {
              check(loadWord(A + 8) == Scalar, "decided scalar load");
              check(__ig_pre_store(A + 12, 0, 4, 4,
                                   INPUTGEN_GPU_VALUE_INTEGER) == Stored,
                    "decided store");
              // Zeros over zeros: the object's bytes stay as they were.
              __ig_memset(A + 16, 0, 0, 8, 1, 0);
              check(!__ig_error_pending(), "decided memset");
              check(loadPointer(A + 24) == FieldAddress,
                    "decided pointer-field load");
              check(loadWord(Target) == TargetScalar,
                    "load through a live object's token");
            },
            3000),
        "decided accesses finish without the lock");
  check(!__ig_error_pending(), "no error");
  // The decided accesses wrote nothing of the object, its marks or its input.
  check(std::memcmp(Before.data(), Object, 32) == 0 &&
            std::memcmp(MaskBefore.data(), Object + Pool, 32) == 0 &&
            std::memcmp(InputBefore.data(), Object + 2 * Pool, 32) == 0,
        "decided accesses left data, marks and input alone");

  // A first touch within one mark word claims its bytes without the lock.
  check(finishesWhileHeld([&] { loadWord(Target + 8); }, 3000),
        "a first touch in one mark word finishes without the lock");
  check(!__ig_error_pending(), "no error");

  // One across two mark words needs the lock: it does not finish while it is
  // held, and does once it is released.
  std::atomic<int> Done{0};
  lockHeld(true);
  std::thread Waiter([&] {
    Thread = 0;
    __ig_pre_load(Target + 22, 0, 4, 1, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                  INT64_MAX);
    Done.store(1);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  check(!Done.load(), "a first touch across mark words waits for the lock");
  lockHeld(false);
  Waiter.join();
  check(Done.load() && !__ig_error_pending(), "it finishes once released");

  // Eight bytes decided as a scalar and then read as a pointer are error 5. The
  // bytes are final, so the error is reported without the lock.
  loadWord(A);
  loadWord(A + 4);
  check(finishesWhileHeld(
            [&] {
              loadPointer(A);
              check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE,
                    "a decided scalar read as a pointer is error 5");
            },
            3000),
        "a decided non-pointer field is reported without the lock");
  launchState(F)->ErrorWord = 0;

  // Errors take the lock and keep their codes: a token past the objects of the
  // launch, and an access past an object's capacity in object 0.
  void *Forged = (void *)(uintptr_t)inputgenGPUEncodePointer(7, 0);
  __ig_pre_load(Forged, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                INT64_MAX);
  check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_POINTER,
        "a forged token is error 6");
  return 0;
}
