// A by-value argument's accesses that need nothing from the shared object take
// no lock: with the lock held by someone who never lets go, a thread's store
// and memset on its own slot, its load of bytes the slot holds, and its first
// load of bytes the shared object has already decided (another thread drew
// them) complete, and give the values the locked path gives. A first load of
// bytes the shared object has not decided waits for the lock, and a pointer
// member the slot holds only part of is error 5, reported without it.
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

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

// struct { int A; int B; int C; int Pad; int *Data; }, the only argument.
static const InputGenGPUByValSlot Table[] = {{0, 0, 24}};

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

// Run Body as GPU thread T while the lock is held; true if it finished.
static bool finishesWhileHeld(unsigned T, std::function<void()> Body,
                              int Milliseconds) {
  std::atomic<int> Done{0};
  lockHeld(true);
  std::thread Worker([&] {
    Thread = T;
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

static uint32_t loadInt(char *P) {
  uint32_t Value;
  std::memcpy(&Value,
              __ig_pre_load(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                            INT64_MAX),
              4);
  return Value;
}

static void storeInt(char *P, uint32_t Value) {
  std::memcpy(__ig_pre_store(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER), &Value,
              4);
}

static uint64_t loadPointerBits(char *P,
                                int Kind = INPUTGEN_GPU_VALUE_POINTER) {
  uint64_t Value;
  std::memcpy(&Value, __ig_pre_load(P, 0, 8, 8, Kind, INT64_MIN, INT64_MAX), 8);
  return Value;
}

int main() {
  auto G = createGenerationFactory({1, 3, 64, 4, /*Seed=*/9});
  check(!!G, "factory");
  Factory F = std::move(G).value();
  Current = &F;
  std::vector<uint8_t> Bytes(sizeof(Table));
  std::memcpy(Bytes.data(), Table, sizeof(Table));
  auto SlotBytes = byValSlotBytes(Bytes);
  check(!!SlotBytes && !addByValSlots(F, SlotBytes.value()), "slots");
  __ig_set_byval_slots(Table, 1);

  char *Args[3];
  char *Struct[3];
  for (unsigned T = 0; T < 3; ++T) {
    Thread = T;
    Args[T] = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
    Struct[T] = reinterpret_cast<char *>(
        loadPointerBits(Args[T], INPUTGEN_GPU_VALUE_BYVAL_POINTER));
  }
  // The first read of each byte, by thread 0, takes the lock: the shared
  // object decides A and the pointer member Data; thread 0 writes B and C.
  Thread = 0;
  uint32_t A = loadInt(Struct[0]);
  uint64_t Data = loadPointerBits(Struct[0] + 16);
  check(!__ig_error_pending(), "setup");

  check(finishesWhileHeld(
            0,
            [&] {
              check(loadInt(Struct[0]) == A, "a load of bytes the slot holds");
              storeInt(Struct[0] + 4, 77);
              check(loadInt(Struct[0] + 4) == 77,
                    "a store then a load of the slot's own bytes");
              void *Set = __ig_pre_memset(Struct[0] + 8, 0, 4, 4);
              check(Set != nullptr, "a memset on the slot");
              check(loadInt(Struct[0] + 8) == 0, "the memset's bytes");
            },
            3000),
        "a thread's own slot accesses finish without the lock");

  check(finishesWhileHeld(
            1,
            [&] {
              check(loadInt(Struct[1]) == A,
                    "a first load of bytes the shared object has decided");
              check(loadPointerBits(Struct[1] + 16) == Data,
                    "a first load of a decided pointer member");
            },
            3000),
        "a first load of decided shared bytes finishes without the lock");
  check(!__ig_error_pending(), "no error");

  // A first load of bytes nobody decided (C of the shared object; thread 0's
  // memset was its own) needs the lock.
  std::atomic<int> Done{0};
  lockHeld(true);
  std::thread Waiter([&] {
    Thread = 1;
    loadInt(Struct[1] + 8);
    Done.store(1);
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  check(!Done.load(), "a first load of undecided shared bytes waits");
  lockHeld(false);
  Waiter.join();
  check(Done.load() && !__ig_error_pending(), "it finishes once released");

  // A pointer member the slot holds only part of: thread 2 writes one byte of
  // Data, then reads it as a pointer. That is error 5, reported without the
  // lock.
  check(finishesWhileHeld(
            2,
            [&] {
              std::memcpy(__ig_pre_store(Struct[2] + 16, 0, 1, 1,
                                         INPUTGEN_GPU_VALUE_INTEGER),
                          "x", 1);
              // An error returns the token, which the program never reads.
              __ig_pre_load(Struct[2] + 16, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER,
                            INT64_MIN, INT64_MAX);
              check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE,
                    "a partly held pointer member is error 5");
            },
            3000),
        "a partly held pointer member is reported without the lock");
  return 0;
}
