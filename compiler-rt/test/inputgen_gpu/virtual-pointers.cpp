// Pointer tokens: the layout of inputgen_gpu_runtime_internal.h at each
// field's limits, the slot limit it puts on a launch, the start-up check that
// local and shared addresses carry no tag (the second build stands in for a
// target whose addresses do), and the callbacks on tokens: which objects a
// token may name, alignment on its offset, the real address a success gives,
// untagged factory addresses, and casts into segment address spaces.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// RUN: %inputgen-gpu-cc -std=c11 -DINPUTGEN_GPU_TEST_ADDRESSES_CARRY_TAG -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.tagged.o
// RUN: %inputgen-gpu-cxx -std=c++17 -DINPUTGEN_GPU_TEST_ADDRESSES_CARRY_TAG -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.tagged.o -o %t.tagged
// RUN: %t.tagged %t.tagged.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace inputgen_gpu;

static void roundTrip(uint64_t Id, int64_t Offset) {
  uint64_t Token = inputgenGPUEncodePointer(Id, Offset);
  assert(inputgenGPUHasPointerTag(Token));
  uint64_t DecodedId = ~0ull;
  int64_t DecodedOffset = 0;
  assert(inputgenGPUDecodePointer(Token, &DecodedId, &DecodedOffset));
  assert(DecodedId == Id && DecodedOffset == Offset);
}

static void checkLayout() {
  // Object 0 of thread 0, and the fields at their limits.
  assert(inputgenGPUEncodePointer(0, 0) == 0x4000000b00000000ull);
  const uint64_t MaxId = INPUTGEN_GPU_MAX_OBJECT_SLOTS - 1;
  const int64_t MinOffset = -((int64_t)1 << 32);
  const int64_t MaxOffset = ((int64_t)1 << 32) - 1;
  for (uint64_t Id : {(uint64_t)0, (uint64_t)1, (uint64_t)12345, MaxId})
    for (int64_t Offset : {MinOffset, (int64_t)-1, (int64_t)0, (int64_t)1,
                           (int64_t)0xfffffff0, MaxOffset})
      roundTrip(Id, Offset);
  assert(inputgenGPUEncodePointer(MaxId, MaxOffset) == 0x7ffffffbffffffffull);
  assert(inputgenGPUEncodePointer(0, MinOffset) == 0x4000000a00000000ull);

  // Alignment and order within an object are the offset's.
  assert(inputgenGPUEncodePointer(7, 0) % 16 == 0);
  assert(inputgenGPUEncodePointer(7, 4) - inputgenGPUEncodePointer(7, 0) == 4);
  assert(inputgenGPUEncodePointer(7, -4) < inputgenGPUEncodePointer(7, 0));

  // Leaving the offset field carries into, or borrows from, the check bits.
  uint64_t Id, Unused;
  int64_t Offset;
  (void)Unused;
  assert(!inputgenGPUDecodePointer(inputgenGPUEncodePointer(3, MaxOffset) + 1,
                                   &Id, &Offset));
  assert(!inputgenGPUDecodePointer(inputgenGPUEncodePointer(3, MinOffset) - 1,
                                   &Id, &Offset));
  // A stride of 2^36 keeps the check bits: the documented limit.
  assert(inputgenGPUDecodePointer(inputgenGPUEncodePointer(3, 0) + (1ull << 36),
                                  &Id, &Offset) &&
         Id == 4 && Offset == 0);

  // Only tag 01 is a token.
  for (uint64_t Tag = 0; Tag < 4; ++Tag)
    assert(inputgenGPUHasPointerTag(Tag << 62 | 0x0000000b00000000ull) ==
           (Tag == 1));
  // Real addresses on NVPTX and AMDGPU carry no tag.
  assert(!inputgenGPUHasPointerTag(0x00007fb69dfffc88ull));
  assert(!inputgenGPUHasPointerTag((1ull << 49) - 1));
  assert(!inputgenGPUHasPointerTag(0xffff800000000000ull));
}

static FactoryConfig geometry(uint32_t Threads, uint32_t ObjectsPerThread) {
  FactoryConfig Config;
  Config.NumTeamsX = Config.NumTeamsY = Config.NumTeamsZ = 1;
  Config.NumThreadsX = Threads;
  Config.NumThreadsY = Config.NumThreadsZ = 1;
  Config.ObjectBytes = 16;
  Config.ObjectsPerThread = ObjectsPerThread;
  return Config;
}

// Each slot of the launch needs its own id, so generate and checked replay
// allow at most 2^26; native replay, which has no tokens, does not ask.
static void checkSlotLimit() {
  assert(!checkPointerIds(geometry(1u << 16, 1u << 10)));
  Error TooMany = checkPointerIds(geometry((1u << 16) + 1, 1u << 10));
  assert(TooMany && TooMany.message().find("too many object slots") !=
                        std::string::npos);
  assert(validateGenerationConfig(geometry((1u << 16) + 1, 1u << 10)));
  assert(!validateGenerationConfig(geometry(1u << 16, 1u << 10)));
}

// A thread whose local or shared addresses carry the tag fails at start-up
// with error 1, after it has marked its slice prepared, so the host reports
// error 1 and writes no record.
static void checkWindows(const std::string &Record) {
  FactoryConfig Config = {1, 1, 64, 2, /*Seed=*/0};
  auto Made = createGenerationFactory(Config);
  assert(Made);
  Factory &F = Made.value();
  void *Object0 = __ig_prepare_thread(F.data(), 8);
#if defined(INPUTGEN_GPU_TEST_ADDRESSES_CARRY_TAG)
  assert(!Object0 && __ig_error_pending());
  Error Written = writeGenerationRecord(Record, F);
  assert(Written &&
         Written.message() == "device GPU thread 0 reported InputGen factory "
                              "error " +
                                  std::to_string(
                                      INPUTGEN_GPU_FACTORY_ERROR_LAYOUT));
#else
  assert(Object0 && !__ig_error_pending());
  __ig_store_result(1, 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!writeGenerationRecord(Record, F));
#endif
}

#if !defined(INPUTGEN_GPU_TEST_ADDRESSES_CARRY_TAG)
static Factory generation(FactoryConfig Config) {
  auto G = createGenerationFactory(Config);
  assert(G);
  return std::move(G).value();
}

static Factory replayOf(const std::string &Path) {
  auto R = createReplayFactory(Path);
  assert(R);
  return std::move(R).value();
}

static InputGenGPUFactorySliceHeader *slice(Factory &F) {
  const InputGenGPUFactoryHeader *H =
      reinterpret_cast<const InputGenGPUFactoryHeader *>(F.data());
  return reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() + inputgenGPUSliceOffset(H->ObjectsPerThread, H->ObjectBytes, 0));
}

static void *loadPointer(void *Field) {
  void *Checked = __ig_pre_load(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER,
                                INT64_MIN, INT64_MAX);
  return __ig_error_pending() ? nullptr : *static_cast<void **>(Checked);
}

static void *storeInt(void *P, int64_t Alignment = 4) {
  return __ig_pre_store(P, 0, 4, Alignment, INPUTGEN_GPU_VALUE_INTEGER);
}

// Object 0 is token id 0, offset 0, in generation and in checked replay. A
// token with wrong check bits, of another thread's object, or of an object no
// relation has given yet is error 6.
static void checkObjectTokens(const std::string &Path) {
  Factory F = generation({1, 1, 64, 3, /*Seed=*/0});
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  assert(reinterpret_cast<uint64_t>(A) == inputgenGPUEncodePointer(0, 0));
  char *Field = static_cast<char *>(loadPointer(A));
  assert(Field == objectToken(A, 1) && slice(F)->ObjectCount == 2);
  // A success gives the real address, a field's later load included.
  char *Real = objectData(F.data(), 3, 64, 0, 0);
  assert(__ig_pre_load(A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                       INT64_MAX) == Real);
  assert(storeInt(A + 8) == Real + 8 && !__ig_error_pending());
  __ig_store_result(0, 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!writeGenerationRecord(Path, F));

  Factory R = replayOf(Path);
  assert(__ig_prepare_thread(R.data(), 16) == A);
  // Two threads, so that object 3 is thread 1's object 0; the host runs as
  // thread 0.
  for (int Case = 0; Case < 3; ++Case) {
    Factory G = generation({1, 2, 64, 3, /*Seed=*/0});
    char *B = static_cast<char *>(__ig_prepare_thread(G.data(), 16));
    loadPointer(B);
    assert(!__ig_error_pending());
    char *Bad = Case == 0   ? objectToken(B, 1) + (1ull << 34)
                : Case == 1 ? objectToken(B, 3)
                            : objectToken(B, 2);
    storeInt(Bad);
    assert(slice(G)->Error == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
  }
}

// In checked replay a recorded object is live only once a relation has given
// its pointer in this run, whatever order the record lists the relations in:
// Live is indexed by the target.
static void checkReplayLiveness(const std::string &Path) {
  Factory F = generation({1, 1, 64, 3, /*Seed=*/0});
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  loadPointer(A);
  loadPointer(A + 8);
  assert(!__ig_error_pending() && slice(F)->ObjectCount == 3);
  __ig_store_result(0, 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!writeGenerationRecord(Path, F));

  // The same record with its two relations swapped: target 2 first.
  std::ifstream In(Path, std::ios::binary);
  std::string Bytes((std::istreambuf_iterator<char>(In)), {});
  In.close();
  const size_t First = sizeof(InputGenGPUInputFileHeader) +
                       sizeof(InputGenGPUFactorySliceHeader);
  const size_t Row = sizeof(InputGenGPUFactoryPointerRelation);
  std::string Swapped = Bytes;
  Swapped.replace(First, Row, Bytes, First + Row, Row);
  Swapped.replace(First + Row, Row, Bytes, First, Row);
  const std::string SwappedPath = Path + ".swapped";
  {
    std::ofstream Out(SwappedPath, std::ios::binary);
    Out.write(Swapped.data(), Swapped.size());
  }
  for (const std::string &Record : {Path, SwappedPath}) {
    // Before its relation has given it, object 1 is error 6.
    Factory R = replayOf(Record);
    A = static_cast<char *>(__ig_prepare_thread(R.data(), 16));
    storeInt(objectToken(A, 1));
    assert(slice(R)->Error == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
    // After it, the store succeeds; object 2 is not live yet.
    R = replayOf(Record);
    A = static_cast<char *>(__ig_prepare_thread(R.data(), 16));
    assert(loadPointer(A) == objectToken(A, 1));
    storeInt(objectToken(A, 1));
    assert(!__ig_error_pending());
    storeInt(objectToken(A, 2));
    assert(slice(R)->Error == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
  }
}

// A record may give a field a pointer back to object zero, which is always
// live; checked replay follows it without touching the liveness table.
static void checkRelationToObjectZero(const std::string &Path) {
  Factory F = generation({1, 1, 64, 3, /*Seed=*/0});
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  loadPointer(A);
  assert(!__ig_error_pending());
  __ig_store_result(0, 0, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!writeGenerationRecord(Path, F));
  std::ifstream In(Path, std::ios::binary);
  std::string Bytes((std::istreambuf_iterator<char>(In)), {});
  In.close();
  const size_t Target = sizeof(InputGenGPUInputFileHeader) +
                        sizeof(InputGenGPUFactorySliceHeader) +
                        offsetof(InputGenGPUFactoryPointerRelation, TargetObject);
  uint32_t Zero = 0;
  Bytes.replace(Target, 4, reinterpret_cast<const char *>(&Zero), 4);
  const std::string ZeroPath = Path + ".zero";
  {
    std::ofstream Out(ZeroPath, std::ios::binary);
    Out.write(Bytes.data(), Bytes.size());
  }
  Factory R = replayOf(ZeroPath);
  A = static_cast<char *>(__ig_prepare_thread(R.data(), 16));
  assert(loadPointer(A) == A && !__ig_error_pending());
  storeInt(A + 8);
  assert(!__ig_error_pending());
}

// Alignment is checked on a token's offset: an object whose real address is
// 16 modulo 32 still takes an access aligned to 32 at offset 0, and not at
// offset 16. Slots of 3 * 48 bytes alternate between 0 and 16 modulo 32.
static void checkAlignment() {
  for (uint32_t K : {0u, 1u}) {
    Factory F = generation({1, 1, 48, 2, /*Seed=*/0});
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    char *Object = K ? static_cast<char *>(loadPointer(A)) : A;
    char *Real = static_cast<char *>(realAddress(Object));
    if ((Real - reinterpret_cast<char *>(F.data())) % 32 != 16)
      continue;
    assert(storeInt(Object, 32) == Real && !__ig_error_pending());
    assert(__ig_pre_memset(Object, 0, 4, 32) == Real && !__ig_error_pending());
    storeInt(Object + 16, 32);
    assert(slice(F)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
    // A memset checks its alignment the same way.
    F = generation({1, 1, 48, 2, /*Seed=*/0});
    A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    __ig_pre_memset(A + 1, 0, 4, 32);
    assert(slice(F)->Error == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
    return;
  }
  assert(false && "no object at 16 modulo 32");
}

// An untagged address inside the factory is error 6: the program is only
// given tokens. A real address outside it is left alone.
static void checkRealAddresses() {
  Factory F = generation({1, 1, 64, 2, /*Seed=*/0});
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  int Local = 0;
  assert(storeInt(&Local) == &Local && !__ig_error_pending());
  storeInt(objectData(F.data(), 2, 64, 0, 0));
  assert(slice(F)->Error == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
  (void)A;
}

// A token converted into a shared, private or constant pointer is error 7; a
// real address is not.
static void checkSegmentCasts() {
  Factory F = generation({1, 1, 64, 2, /*Seed=*/0});
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  int Local = 0;
  __ig_check_segment_cast(&Local);
  assert(!__ig_error_pending());
  __ig_check_segment_cast(A + 4);
  assert(slice(F)->Error == INPUTGEN_GPU_FACTORY_ERROR_SEGMENT_CAST);
}
#endif

int main(int, char **Argv) {
  checkLayout();
  checkSlotLimit();
  checkWindows(Argv[1]);
#if !defined(INPUTGEN_GPU_TEST_ADDRESSES_CARRY_TAG)
  checkObjectTokens(Argv[1]);
  checkReplayLiveness(Argv[1]);
  checkRelationToObjectZero(Argv[1]);
  checkAlignment();
  checkRealAddresses();
  checkSegmentCasts();
#endif
  return 0;
}
