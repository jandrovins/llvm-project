// Objects of a launch never move: object 0 starts the pool and each object
// takes its first piece of ObjectBytes from the pool's top, in the order
// relations create them, so with nothing grown object K > 0 starts at the
// arguments' reservation plus (K - 1) objects of ObjectBytes. An access past an
// object's capacity grows it in the launch, by pieces that never move, and
// records the largest end it needed; one past the largest object a pool of
// MaxPoolBytes could hold is error 3, as is one past a replay's recorded
// capacity. An access across two pieces apart in the pool is error 9. A pool
// with no room for a new object is error 8, a launch with no object id left
// error 2. Every thread of a launch reaches the same objects, whatever order
// their accesses come in.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>
#include <string>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static constexpr uint64_t ObjectBytes = 64;

static Factory generation(uint32_t Threads = 1, uint32_t Objects = 4,
                          uint64_t PoolBytes = 0, uint64_t MaxPoolBytes = 0) {
  FactoryConfig Config{1, Threads, ObjectBytes, Objects, /*Seed=*/0};
  Config.PoolBytes = PoolBytes;
  Config.MaxPoolBytes = MaxPoolBytes;
  auto G = createGenerationFactory(Config);
  assert(G);
  return std::move(G).value();
}

static void *load(void *P, int Size, int Kind = INPUTGEN_GPU_VALUE_INTEGER) {
  return __ig_pre_load(P, 0, Size, Size, Kind, INT64_MIN, INT64_MAX);
}

static char *loadPointer(char *Field) {
  return *static_cast<char **>(load(Field, 8, INPUTGEN_GPU_VALUE_POINTER));
}

static char *pool(Factory &F) { return reinterpret_cast<char *>(objectData(F, 0)); }

// Fixed places, in the order relations create the objects.
static void places() {
  Factory F = generation();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *O1 = loadPointer(A + 8);
  char *O2 = loadPointer(A);
  char *O3 = loadPointer(O2);
  assert(O1 == objectToken(A, 1) && O2 == objectToken(A, 2) &&
         O3 == objectToken(A, 3));
  // A generation reserves ObjectBytes for object 0, whose size it does not
  // know before the first thread starts.
  for (uint32_t K = 1; K < 4; ++K)
    assert(realAddress(objectToken(A, K)) == pool(F) + K * ObjectBytes);
  assert(!__ig_error_pending() && objectCount(F) == 4);
}

// Past an object's capacity: the object grows, its first piece staying where
// it is, and the launch records the largest end needed, rounded up to 16. An
// access at a piece boundary is served in place when the pieces lie next to
// each other in the pool. The largest object a pool may hold bounds it.
static void grows() {
  for (uint64_t Offset : {ObjectBytes - 4, ObjectBytes, 3 * ObjectBytes}) {
    Factory F = generation();
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    char *O1 = loadPointer(A);
    char *Before = static_cast<char *>(realAddress(O1));
    char *Got = static_cast<char *>(__ig_pre_load(
        O1 + Offset, 0, 8, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX));
    assert(!__ig_error_pending() &&
           neededObjectBytes(F) == ((Offset + 8 + 15) & ~uint64_t(15)));
    assert(objectData(F, 1) == reinterpret_cast<uint8_t *>(Before));
    // Nothing else took the pool, so the new pieces follow the first one and
    // the object is one run of the pool.
    assert(Got == Before + Offset);
  }
  // The largest end any access needed, as far as the threads got.
  Factory F = generation(2);
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *O1 = loadPointer(A);
  Thread = 1;
  __ig_prepare_thread(F.data(), 16);
  load(O1 + 200, 4);
  Thread = 0;
  load(O1 + 100, 4);
  assert(!__ig_error_pending() && neededObjectBytes(F) == 208);
  // Across two pieces apart in the pool, which no one address reaches: error
  // 9, with the end needed. A's second piece comes after B's first.
  F = generation();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  O1 = loadPointer(A);
  loadPointer(A + 8);
  load(O1 + ObjectBytes, 4);
  assert(!__ig_error_pending());
  __ig_pre_load(O1 + ObjectBytes - 4, 0, 8, 4, INPUTGEN_GPU_VALUE_INTEGER,
                INT64_MIN, INT64_MAX);
  assert(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_OBJECT &&
         neededObjectBytes(F) == 80);
  // An access no object of the largest pool could hold is error 3.
  F = generation(1, 4, 0, 4096);
  Thread = 0;
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  O1 = loadPointer(A);
  load(O1 + 4096, 4);
  assert(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

// Ids and the pool's room.
static void limits() {
  Factory Ids = generation(1, 2);
  char *A = static_cast<char *>(__ig_prepare_thread(Ids.data(), 16));
  loadPointer(A);
  assert(!__ig_error_pending());
  // A failed callback gives back its argument, which the program never uses.
  load(A + 8, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(launchError(Ids) == INPUTGEN_GPU_FACTORY_ERROR_CAPACITY &&
         objectCount(Ids) == 2);
  Factory Room = generation(1, 4, 2 * ObjectBytes);
  A = static_cast<char *>(__ig_prepare_thread(Room.data(), 16));
  loadPointer(A);
  assert(!__ig_error_pending());
  load(A + 8, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(launchError(Room) == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
         launchState(Room)->PoolFailure == INPUTGEN_GPU_POOL_CREATION &&
         objectCount(Room) == 2);
  // No room for an object to grow.
  Factory Full = generation(1, 4, 2 * ObjectBytes);
  A = static_cast<char *>(__ig_prepare_thread(Full.data(), 16));
  load(loadPointer(A) + ObjectBytes, 4);
  assert(launchError(Full) == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
         launchState(Full)->PoolFailure == INPUTGEN_GPU_POOL_GROWTH &&
         neededObjectBytes(Full) == ObjectBytes + 16);
}

// Two threads reach the same objects in either order, and a record replays at
// the recorded capacity, where an access past it is error 3.
static void shared(const std::string &Path) {
  for (bool Reverse : {false, true}) {
    Factory F = generation(2);
    char *Objects[2];
    for (unsigned Step = 0; Step < 2; ++Step) {
      Thread = Reverse ? 1 - Step : Step;
      char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
      Objects[Thread] = loadPointer(A);
    }
    assert(Objects[0] == Objects[1] && objectCount(F) == 2);
    Thread = 0;
    uint32_t Value = *static_cast<uint32_t *>(load(Objects[0] + 60, 4));
    Thread = 1;
    assert(*static_cast<uint32_t *>(load(Objects[1] + 60, 4)) == Value);
    assert(!__ig_error_pending());
    assert(!writeGenerationRecord(Path, F));
  }
  auto R = createReplayFactory(Path);
  assert(R);
  Factory Replay = std::move(R).value();
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  char *O1 = loadPointer(A);
  load(O1 + ObjectBytes, 4);
  assert(launchError(Replay) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

int main(int, char **Argv) {
  places();
  grows();
  limits();
  shared(Argv[1]);
}
