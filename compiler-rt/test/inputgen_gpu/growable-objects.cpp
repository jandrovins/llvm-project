// Objects grow by moving, in a pool the launch shares. An access past an
// object's capacity takes a new block from the pool's top: the access's end
// rounded up to 16, or twice the old capacity if that is more, at most the
// largest pool. The old capacity's data, masks and saved input go with it, so
// every byte keeps its value and state, and tokens keep naming the object. A
// full pool is error 8, an access no pool could hold error 3, and a thread
// with no object id left error 2. Two threads growing in either interleaving
// give byte-identical records, which checked replay reads at the recorded
// capacities, never growing. Row K - 1 holds object K's place and size,
// whichever relation it holds.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static std::string Path;

static void *load(void *P, int Size, int Kind = INPUTGEN_GPU_VALUE_INTEGER,
                  int Align = 0) {
  return __ig_pre_load(P, 0, Size, Align ? Align : Size, Kind, INT64_MIN,
                       INT64_MAX);
}

// As the generate image does, an access runs only if its callback reported
// no error: a failed callback gives back the token, which is no address.
static uint32_t load32(char *P) {
  uint32_t V = 0;
  void *Checked = load(P, 4);
  if (!__ig_error_pending())
    std::memcpy(&V, Checked, 4);
  return V;
}

static void store32(char *P, uint32_t V) {
  void *Checked = __ig_pre_store(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
  if (!__ig_error_pending())
    std::memcpy(Checked, &V, 4);
}

static char *loadPointer(char *P, int Align = 8) {
  char *V = nullptr;
  void *Checked = load(P, 8, INPUTGEN_GPU_VALUE_POINTER, Align);
  if (!__ig_error_pending())
    std::memcpy(&V, Checked, 8);
  return V;
}

static InputGenGPUFactorySliceHeader *slice(Factory &F, uint32_t T) {
  auto *H = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  return reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() + inputgenGPUSliceOffset(H->ObjectsPerThread, T));
}

static InputGenGPUFactoryPointerRelation &row(Factory &F, uint32_t T,
                                              uint32_t K) {
  return inputgenGPURelations(slice(F, T))[K - 1];
}

static char *pool(Factory &F) {
  auto *H = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  return reinterpret_cast<char *>(F.data()) +
         inputgenGPUPoolOffset(H->ObjectsPerThread, H->NumGPUThreads);
}

static uint64_t poolTop(Factory &F) {
  return reinterpret_cast<InputGenGPUFactoryHeader *>(F.data())->PoolTop;
}

static Factory make(uint32_t Threads, uint64_t ObjectBytes, uint32_t Objects,
                    uint64_t PoolBytes, uint64_t MaxPoolBytes) {
  FactoryConfig C;
  C.NumThreadsX = Threads;
  C.ObjectBytes = ObjectBytes;
  C.ObjectsPerThread = Objects;
  C.PoolBytes = PoolBytes;
  C.MaxPoolBytes = MaxPoolBytes;
  auto G = createGenerationFactory(C);
  assert(G);
  return std::move(G).value();
}

using Bytes = std::string;

static Bytes readFile(const std::string &Name) {
  std::ifstream In(Name, std::ios::binary);
  return Bytes((std::istreambuf_iterator<char>(In)), {});
}

static void writeFile(const std::string &Name, const Bytes &B) {
  std::ofstream Out(Name, std::ios::binary);
  Out.write(B.data(), B.size());
}

// Grants, moves and what a move keeps, in one thread with 64-byte objects, a
// pool of 1024 bytes and objects of at most 4096.
static void movesKeepBytes() {
  Thread = 0;
  Factory F = make(1, 64, 4, 1024, 4096);
  const uint64_t P = maskDistance(F.data());
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  // Object 0 holds the pool's first 64 bytes; each grant takes the next 64.
  assert(poolTop(F) == 64);
  char *O1 = loadPointer(A);
  char *O2 = loadPointer(A + 8);
  assert(objectData(F.data(), 0, 1) == pool(F) + 64 &&
         objectData(F.data(), 0, 2) == pool(F) + 128 && poolTop(F) == 192);

  // Input, a store, input overwritten by a store, and unseen bytes, in that
  // order from offset 0; an i128 at 16.
  uint32_t Input = load32(O1);
  store32(O1 + 4, 77);
  uint32_t Overwritten = load32(O1 + 8);
  store32(O1 + 8, 99);
  uint64_t Wide[2];
  std::memcpy(Wide, load(O1 + 16, 16, INPUTGEN_GPU_VALUE_INTEGER128), 16);
  char *Old = objectData(F.data(), 0, 1);

  // Past the capacity: the object moves to the pool's top, at twice its
  // capacity, and keeps every byte's value and state.
  uint32_t Past = load32(O1 + 64);
  (void)Past;
  assert(!__ig_error_pending());
  char *New = objectData(F.data(), 0, 1);
  assert(New == pool(F) + 192 && row(F, 0, 1).Capacity == 128 &&
         poolTop(F) == 320);
  assert(load32(O1) == Input && load32(O1 + 4) == 77 && load32(O1 + 8) == 99);
  uint64_t WideAgain[2];
  std::memcpy(WideAgain, load(O1 + 16, 16, INPUTGEN_GPU_VALUE_INTEGER128), 16);
  assert(!std::memcmp(Wide, WideAgain, 16));
  const unsigned char *Mask =
      reinterpret_cast<const unsigned char *>(New) + P;
  assert(Mask[0] == INPUTGEN_GPU_BYTE_INPUT &&
         Mask[4] == INPUTGEN_GPU_BYTE_NOT_INPUT &&
         Mask[8] == INPUTGEN_GPU_BYTE_INPUT &&
         Mask[12] == INPUTGEN_GPU_BYTE_UNSEEN &&
         Mask[64] == INPUTGEN_GPU_BYTE_INPUT &&
         Mask[68] == INPUTGEN_GPU_BYTE_UNSEEN);
  // The saved input of the overwritten bytes is still the value first read.
  uint32_t Saved;
  std::memcpy(&Saved, New + 2 * P + 8, 4);
  assert(Saved == Overwritten);

  // The old block's data, mask and saved input, by address, are error 6: the
  // program is only ever given tokens.
  for (uint64_t Region = 0; Region < 3; ++Region) {
    // Prepare again, so that each address's error is the first.
    __ig_prepare_thread(F.data(), 16);
    __ig_pre_load(Old + Region * P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER,
                  INT64_MIN, INT64_MAX);
    assert(slice(F, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
  }
}

// A second move, the end of an access past twice the capacity, a scalar and
// a memset straddling the end, a packed pointer field moving with its object,
// and a full pool.
static void growthRule() {
  Thread = 0;
  Factory F = make(1, 64, 4, 1024, 4096);
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *O1 = loadPointer(A);
  // A pointer field at offset 4, packed: its first touch gives it object 2.
  char *O2 = loadPointer(O1 + 4, 1);
  assert(O2 == objectToken(A, 2) && poolTop(F) == 192);
  load32(O1 + 64); // 64 bytes at 64: twice the capacity, 128.
  assert(row(F, 0, 1).Capacity == 128 && poolTop(F) == 320);
  // 304 bytes at 192: the access's end, past twice the capacity.
  load32(O1 + 300);
  assert(row(F, 0, 1).Capacity == 304 && poolTop(F) == 624 &&
         objectData(F.data(), 0, 1) == pool(F) + 320);
  // The packed field moved with its object and still names object 2.
  assert(loadPointer(O1 + 4, 1) == O2);
  // An 8-byte scalar straddling object 2's end, then a memset crossing it.
  load(O2 + 60, 8, INPUTGEN_GPU_VALUE_INTEGER, 4);
  assert(row(F, 0, 2).Capacity == 128 && poolTop(F) == 752);
  __ig_pre_memset(O2 + 120, 0, 16, 1);
  assert(row(F, 0, 2).Capacity == 256 && poolTop(F) == 1008);
  assert(!__ig_error_pending());
  // No room for twice 304: error 8, and the object is as it was.
  load32(O1 + 500);
  assert(slice(F, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
         row(F, 0, 1).Capacity == 304 &&
         objectData(F.data(), 0, 1) == pool(F) + 320);
}

// The limits: object ids, the largest pool, object 0 and an object's start.
static void limits() {
  Thread = 0;
  // Two ids: arguments and one object. A second pointer field is error 2.
  Factory Ids = make(1, 64, 2, 4096, 4096);
  char *A = static_cast<char *>(__ig_prepare_thread(Ids.data(), 16));
  loadPointer(A);
  loadPointer(A + 8);
  assert(slice(Ids, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_CAPACITY);

  // An access ending past the largest pool, 1024 here, is error 3.
  Factory Far = make(1, 64, 2, 1024, 1024);
  A = static_cast<char *>(__ig_prepare_thread(Far.data(), 16));
  char *O1 = loadPointer(A);
  load32(O1 + 1024);
  assert(slice(Far, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  // Object 0 never grows, and an access before an object is error 3.
  Factory Edges = make(1, 64, 2, 4096, 4096);
  A = static_cast<char *>(__ig_prepare_thread(Edges.data(), 16));
  load32(A + 16);
  assert(slice(Edges, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  A = static_cast<char *>(__ig_prepare_thread(Edges.data(), 16));
  O1 = loadPointer(A);
  load32(O1 - 4);
  assert(slice(Edges, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  // Past the largest pool, an object is at most 0xfffffff0 bytes, so that
  // its offsets fit a token: an access ending past that is error 3, one
  // ending at it asks the pool for 0xfffffff0 bytes and is error 8.
  const uint64_t Largest = (uint64_t(1) << 36) - 16;
  Factory Huge = make(1, 64, 2, 1024, Largest);
  A = static_cast<char *>(__ig_prepare_thread(Huge.data(), 16));
  O1 = loadPointer(A);
  load(O1 + 0xfffffff0ull, 16);
  assert(slice(Huge, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  A = static_cast<char *>(__ig_prepare_thread(Huge.data(), 16));
  O1 = loadPointer(A);
  load(O1 + 0xffffffe0ull, 16);
  assert(slice(Huge, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_POOL);
  assert(row(Huge, 0, 1).Capacity == 64);
}

// Each thread's program: an object grown twice, and a second one grown once.
static int64_t program(char *A) {
  char *O1 = loadPointer(A);
  int64_t Sum = load32(O1);
  Sum += load32(O1 + 100);
  char *O2 = loadPointer(A + 8);
  Sum += 3 * load32(O2 + 200);
  Sum += 5 * load32(O1 + 400);
  return Sum;
}

// Two threads run the program one step each in turn, or one after the other:
// their blocks interleave differently, and the records are the same bytes.
static Bytes interleaved(bool Alternate, int64_t Sums[2]) {
  Factory F = make(2, 64, 3, 8192, 8192);
  char *A[2];
  for (Thread = 0; Thread < 2; ++Thread)
    A[Thread] = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  if (Alternate) {
    // Thread 1 first, then the steps alternate.
    char *O1[2], *O2[2];
    for (unsigned T : {1, 0}) {
      Thread = T;
      O1[T] = loadPointer(A[T]);
      Sums[T] = load32(O1[T]);
    }
    for (unsigned T : {1, 0}) {
      Thread = T;
      Sums[T] += load32(O1[T] + 100);
    }
    for (unsigned T : {0, 1}) {
      Thread = T;
      O2[T] = loadPointer(A[T] + 8);
      Sums[T] += 3 * load32(O2[T] + 200);
    }
    for (unsigned T : {1, 0}) {
      Thread = T;
      Sums[T] += 5 * load32(O1[T] + 400);
    }
  } else {
    for (Thread = 0; Thread < 2; ++Thread)
      Sums[Thread] = program(A[Thread]);
  }
  for (Thread = 0; Thread < 2; ++Thread) {
    __ig_store_result(uint64_t(Sums[Thread]), 0, INPUTGEN_GPU_VALUE_INTEGER);
    assert(!__ig_error_pending());
  }
  // Where thread 1's first object ended up depends on the interleaving.
  assert(row(F, 1, 1).Base * 16 == (Alternate ? 1056 : 1472));
  std::string Name = Path + (Alternate ? ".alternate" : ".sequential");
  assert(!writeGenerationRecord(Name, F));
  return readFile(Name);
}

static void determinism() {
  int64_t Sequential[2], Alternate[2];
  Bytes First = interleaved(false, Sequential);
  Bytes Second = interleaved(true, Alternate);
  assert(First == Second && Sequential[0] == Alternate[0] &&
         Sequential[1] == Alternate[1] && Sequential[0] != Sequential[1]);

  // Checked replay places each object at its recorded capacity and never
  // grows it: the same program reads the same values, and an access past a
  // recorded capacity is error 3.
  writeFile(Path, First);
  auto R = createReplayFactory(Path);
  assert(R);
  Factory Replay = std::move(R).value();
  for (Thread = 0; Thread < 2; ++Thread) {
    char *A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
    assert(program(A) == Sequential[Thread] && !__ig_error_pending());
    assert(row(Replay, Thread, 1).Capacity == 416 &&
           row(Replay, Thread, 2).Capacity == 208);
  }
  Thread = 0;
  char *A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  load32(loadPointer(A) + 416);
  assert(slice(Replay, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

// Row K - 1 holds object K's place and size whatever relation it holds: with
// the two relations swapped in the record, each object keeps its capacity.
static void swappedRelations() {
  Thread = 0;
  Factory F = make(1, 64, 3, 4096, 4096);
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *O1 = loadPointer(A);
  char *O2 = loadPointer(A + 8);
  load32(O1 + 100); // Object 1 grows to 128; object 2 keeps 64.
  load32(O2);
  assert(row(F, 0, 1).Capacity == 128 && row(F, 0, 2).Capacity == 64);
  assert(!writeGenerationRecord(Path, F));
  Bytes Record = readFile(Path);
  // The record header (96 bytes), the slice header (48), then two 32-byte
  // rows: swap their relations, the first five words, and keep the rest.
  const size_t Rows = 96 + 48;
  Bytes Swapped = Record;
  std::memcpy(&Swapped[Rows], &Record[Rows + 32], 20);
  std::memcpy(&Swapped[Rows + 32], &Record[Rows], 20);
  writeFile(Path, Swapped);
  auto R = createReplayFactory(Path);
  assert(R);
  Factory Replay = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  O1 = loadPointer(A);
  O2 = loadPointer(A + 8);
  assert(O1 == objectToken(A, 1) && O2 == objectToken(A, 2));
  load32(O1 + 100);
  assert(!__ig_error_pending());
  load32(O2 + 100);
  assert(slice(Replay, 0)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

int main(int, char **Argv) {
  Path = Argv[1];
  movesKeepBytes();
  growthRule();
  limits();
  determinism();
  swappedRelations();
  return 0;
}
