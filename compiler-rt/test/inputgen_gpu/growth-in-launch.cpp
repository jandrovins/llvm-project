// Objects grow inside the launch by pieces that never move, so an address a
// callback gave before a growth stays the bytes' address. Threads are
// interleaved by hand, as the device may run them: a callback's address is
// used only after a peer grew the object. Checked here:
//  - a store, an atomic and a fill through addresses from before a peer's
//    growth land in the object, next to the peer's writes in the new piece;
//  - a decided byte is served without the lock while the lock is held, and an
//    access past the object's end waits for the lock (hook 3);
//  - a fill across pieces apart in the pool writes each piece's part and
//    nothing between them, keeps the saved input, and writes and marks nothing
//    when its last piece does not fit (error 8);
//  - a piece the pool cannot hold whole is clipped to what it has left (a pool
//    of 4608 bytes holds an access to byte 2048 of an object of 1024 first
//    bytes, as the base's rerun did);
//  - an object reached only through a pointer field far in records that far;
//  - an access across pieces apart in the pool is error 9, and the reruns
//    retryConfig gives end: straddles at 1023, then 4095;
//  - only the thread whose error 8 won writes why the pool ran out;
//  - the piece arithmetic at the largest object a token reaches.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -DINPUTGEN_GPU_TEST_HOOKS -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -pthread -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <atomic>
#include <cassert>
#include <cstring>
#include <functional>
#include <thread>

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static std::atomic<int> LockMissed{0};
static std::function<void()> BeforeFillWrites;
extern "C" void inputgen_test_hook(int Point) {
  if (Point == 3)
    LockMissed.store(1);
  if (Point == 4 && BeforeFillWrites) {
    auto Peer = std::move(BeforeFillWrites);
    BeforeFillWrites = nullptr;
    Peer();
  }
}

static Factory generation(uint32_t Threads, uint64_t ObjectBytes,
                          uint64_t PoolBytes = 0, uint64_t MaxPoolBytes = 0) {
  FactoryConfig Config{1, Threads, ObjectBytes, 8, /*Seed=*/0};
  Config.PoolBytes = PoolBytes;
  Config.MaxPoolBytes = MaxPoolBytes;
  auto G = createGenerationFactory(Config);
  assert(G);
  return std::move(G).value();
}

static char *start(Factory &F, unsigned T) {
  Thread = T;
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 64));
  assert(Args);
  return Args;
}

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

static uint32_t *wordAt(char *P) {
  return static_cast<uint32_t *>(__ig_pre_load(
      P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX));
}

static uint32_t *storeAt(char *P) {
  return static_cast<uint32_t *>(
      __ig_pre_store(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER));
}

static const InputGenGPUObjectPieces *row(Factory &F, uint32_t Object) {
  const InputGenGPUFactoryHeader *H = header(F);
  return reinterpret_cast<const InputGenGPUObjectPieces *>(
             F.data() +
             inputgenGPUPieceTableOffset(H->NumGPUThreads, H->MaxObjects)) +
         (Object - 1);
}

// A store, an atomic and a fill whose addresses a callback gave before a peer
// grew the object.
static void addressesSurviveGrowth() {
  Factory F = generation(2, 64);
  char *O = loadPointer(start(F, 0));
  start(F, 1);
  // Thread 0 resolves three accesses in the first piece.
  Thread = 0;
  uint32_t *Stored = storeAt(O + 8);
  uint32_t *Atomic = wordAt(O + 16);
  uint32_t Before = *Atomic;
  // Thread 1 grows the object three times and writes its last piece.
  Thread = 1;
  *storeAt(O + 300) = 31;
  assert(!__ig_error_pending() && row(F, 1)->End == 32);
  // Thread 0's accesses then run, through their old addresses.
  Thread = 0;
  *Stored = 7;
  __atomic_fetch_add(Atomic, 5, __ATOMIC_RELAXED);
  // Both threads see every write, through new callbacks.
  for (unsigned T : {0u, 1u}) {
    Thread = T;
    assert(*wordAt(O + 8) == 7 && *wordAt(O + 16) == Before + 5 &&
           *wordAt(O + 300) == 31 && !__ig_error_pending());
  }

  // A fill whose range was checked before a peer grew the object (hook 4),
  // and the peer's write in the new piece.
  Factory G = generation(2, 64);
  O = loadPointer(start(G, 0));
  start(G, 1);
  Thread = 0;
  uint32_t Input = *wordAt(O + 4);
  BeforeFillWrites = [&] {
    unsigned Was = Thread;
    Thread = 1;
    *storeAt(O + 200) = 99;
    Thread = Was;
  };
  __ig_memset(O + 8, 0, 0x5a, 32, 1, 0);
  assert(!BeforeFillWrites && !__ig_error_pending());
  for (unsigned T : {0u, 1u}) {
    Thread = T;
    assert(*wordAt(O + 8) == 0x5a5a5a5a && *wordAt(O + 36) == 0x5a5a5a5a &&
           *wordAt(O + 4) == Input && *wordAt(O + 200) == 99);
  }
}

// The unlocked path serves a decided byte while the lock is held; an access
// past the object's end takes the lock, here only once the test releases it.
static void decidedBytesSkipTheLock() {
  Factory F = generation(1, 64);
  char *O = loadPointer(start(F, 0));
  uint32_t Value = *wordAt(O);
  auto *Lock = &launchState(F)->Lock;
  __atomic_store_n(Lock, 1u, __ATOMIC_RELEASE);
  LockMissed.store(0);
  assert(*wordAt(O) == Value && !LockMissed.load());
  std::thread Grower([&] {
    Thread = 0;
    *storeAt(O + 100) = 3;
  });
  while (!LockMissed.load())
    std::this_thread::yield();
  __atomic_store_n(Lock, 0u, __ATOMIC_RELEASE);
  Grower.join();
  Thread = 0;
  assert(*wordAt(O + 100) == 3 && !__ig_error_pending());
}

// A fill across A's pieces, which B's first piece separates.
static void fillsAcrossPieces() {
  Factory F = generation(1, 64);
  char *Args = start(F, 0);
  char *A = loadPointer(Args);
  char *B = loadPointer(Args + 8);
  uint32_t Input = *wordAt(A + 60);
  *storeAt(A + 64) = 1;
  uint32_t BWord = *wordAt(B + 60);
  assert(row(F, 1)->Bases[1] != row(F, 1)->Bases[0] + 4);
  __ig_memset(A + 56, 0, 0x11, 16, 1, 0);
  assert(!__ig_error_pending());
  assert(*wordAt(A + 56) == 0x11111111 && *wordAt(A + 60) == 0x11111111 &&
         *wordAt(A + 64) == 0x11111111 && *wordAt(A + 68) == 0x11111111);
  assert(*wordAt(B + 60) == BWord && !__ig_error_pending());
  // The byte read before the fill keeps its saved input.
  uint8_t *Saved = objectData(F, 1, 60) + 2 * header(F)->PoolBytes;
  uint32_t Kept;
  std::memcpy(&Kept, Saved, 4);
  assert(Kept == Input);

  // A fill whose last piece the pool cannot hold writes and marks nothing.
  Factory Small = generation(1, 64, 3 * 64);
  Args = start(Small, 0);
  A = loadPointer(Args);
  loadPointer(Args + 8);
  __ig_memset(A + 32, 0, 0x22, 64, 1, 0);
  assert(launchError(Small) == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
         launchState(Small)->PoolFailure == INPUTGEN_GPU_POOL_GROWTH);
  const uint8_t *Data = objectData(Small, 1);
  const uint8_t *Mask = Data + header(Small)->PoolBytes;
  for (int I = 32; I < 64; ++I)
    assert(Data[I] == 0 && Mask[I] == INPUTGEN_GPU_BYTE_UNSEEN);
}

// A piece the pool cannot hold whole is clipped, when what is left holds the
// access; past that, the object can grow no more (error 8).
static void clipped() {
  Factory F = generation(1, 1024, 4608, 4608);
  char *A = loadPointer(start(F, 0));
  *wordAt(A + 2048);
  assert(!__ig_error_pending() && row(F, 1)->End * 16 == 3584 &&
         launchState(F)->PoolTop == 4608);
  *wordAt(A + 3580);
  assert(!__ig_error_pending());
  *wordAt(A + 3584);
  assert(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
         launchState(F)->PoolFailure == INPUTGEN_GPU_POOL_GROWTH);
  // The largest object a pool holds clips it too, and bounds it.
  Factory L = generation(1, 1024, 8192, 8192);
  A = loadPointer(start(L, 0));
  *wordAt(A + 4096);
  assert(!__ig_error_pending() && row(L, 1)->End * 16 == 7168);
  *wordAt(A + 8192);
  assert(launchError(L) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

// An object reached only through a pointer field at 1024 records that far.
static void farPointerField(const char *Record) {
  Factory F = generation(1, 64, 1 << 16, 1 << 16);
  char *A = loadPointer(start(F, 0));
  loadPointer(A + 1024);
  assert(!__ig_error_pending() && objectCount(F) == 3);
  assert(!writeGenerationRecord(Record, F));
  auto R = createReplayFactory(Record);
  assert(R && R.value().Capacities[1] == 1040);
}

// An i16 at a piece boundary, when B's first piece separates A's pieces:
// error 9; the rerun's first pieces hold it, and a later straddle at 4095
// runs once more.
static void straddles() {
  FactoryConfig Config{1, 1, 1024, 8, /*Seed=*/0};
  Config.PoolBytes = Config.MaxPoolBytes = 65536;
  MemoryNeeds Needs;
  auto Run = [&](uint64_t At) {
    auto G = createGenerationFactory(Config);
    assert(G);
    Factory F = std::move(G).value();
    char *Args = start(F, 0);
    char *A = loadPointer(Args);
    loadPointer(Args + 8);
    // A grows past its first piece after B took the pool.
    *wordAt(A + Config.ObjectBytes);
    __ig_pre_load(A + At, 0, 2, 1, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                  INT64_MAX);
    return F;
  };
  Factory First = Run(1023);
  assert(launchError(First) == INPUTGEN_GPU_FACTORY_ERROR_OBJECT &&
         neededObjectBytes(First) == 1040);
  auto Next = retryConfig(First, Needs);
  assert(Next && Next->ObjectBytes == 4096);
  Config = *Next;
  // The straddle at 1023 now lies in the first piece.
  Factory Second = Run(1023);
  assert(!__ig_error_pending());
  Second = Run(4095);
  assert(launchError(Second) == INPUTGEN_GPU_FACTORY_ERROR_OBJECT);
  Next = retryConfig(Second, Needs);
  assert(Next && Next->ObjectBytes == 4112);
  Config = *Next;
  Factory Third = Run(4095);
  assert(!__ig_error_pending());
}

// Two threads' errors 8 in either order: the reason is the first one's.
static void poolReasonOfTheFirst() {
  for (bool GrowFirst : {true, false}) {
    Factory F = generation(2, 64, 3 * 64);
    char *Args = start(F, 0);
    char *A = loadPointer(Args);
    loadPointer(Args + 8);
    start(F, 1);
    auto Grow = [&] { Thread = 0; wordAt(A + 64); };
    // A failed callback gives back its token, which is not read.
    auto Create = [&] {
      Thread = 1;
      __ig_pre_load(Args + 16, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                    INT64_MAX);
    };
    if (GrowFirst) {
      Grow();
      Create();
    } else {
      Create();
      Grow();
    }
    assert(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
           launchErrorThread(F) == (GrowFirst ? 0u : 1u) &&
           launchState(F)->PoolFailure ==
               (GrowFirst ? INPUTGEN_GPU_POOL_GROWTH
                          : INPUTGEN_GPU_POOL_CREATION));
  }
}

// Piece arithmetic up to the largest object: from a first capacity of 16, the
// last byte a token reaches is in piece 28, of the 30 a row has.
static void pieceArithmetic() {
  uint64_t Start;
  assert(inputgenGPUPieceOf(16, 15, &Start) == 0 && Start == 0);
  assert(inputgenGPUPieceOf(16, 16, &Start) == 1 && Start == 16);
  assert(inputgenGPUPieceOf(16, 31, &Start) == 1 && Start == 16);
  assert(inputgenGPUPieceOf(16, 32, &Start) == 2 && Start == 32);
  assert(inputgenGPUPieceOf(16, INPUTGEN_GPU_MAX_OBJECT_BYTES - 1, &Start) ==
             28 &&
         Start == uint64_t(1) << 31);
  assert(28 < INPUTGEN_GPU_MAX_PIECES);
  assert(inputgenGPUPieceOf(1024, 3071, &Start) == 2 && Start == 2048);
}

int main(int, char **Argv) {
  addressesSurviveGrowth();
  decidedBytesSkipTheLock();
  fillsAcrossPieces();
  clipped();
  farPointerField(Argv[1]);
  straddles();
  poolReasonOfTheFirst();
  pieceArithmetic();
  return 0;
}
