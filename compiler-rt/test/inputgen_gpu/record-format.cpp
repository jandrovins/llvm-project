// Pin the exact bytes of a version 16 record, with and without input globals, strict parsing of malformed
// records, and that a rejected generation never touches the output file. The
// expected bytes are spelled out rather than built from the shared structs, so
// that this notices a format change those structs would hide.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c \
// RUN:   %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.runtime.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include \
// RUN:   -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp \
// RUN:   %s %t.runtime.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace inputgen_gpu;

using Bytes = std::string;

static constexpr size_t ObjectSize = 64;

static void put(Bytes &B, uint64_t Value, unsigned Size) {
  for (unsigned I = 0; I < Size; ++I)
    B.push_back(char(Value >> (8 * I)));
}

// Append a slice header: only the object count and the argument size are set.
static void putSliceHeader(Bytes &B, uint32_t ObjectCount) {
  put(B, 0, 4); // Prepared.
  put(B, 0, 4); // Error.
  put(B, ObjectCount, 4);
  put(B, 0, 4);  // Result kind.
  put(B, 16, 8); // Argument bytes.
  put(B, 0, 8);  // Result bits, low word.
  put(B, 0, 8);  // Result bits, high word.
  put(B, 0, 8);  // Argument base: a record holds no place.
}

// The recorded objects' data and masks, as replay starts them: Size bytes of
// each, where Runs gives each stretch of input as {offset, bytes...}. Bytes
// that are not input are zero in both.
static Bytes pool(size_t Size,
                  std::initializer_list<std::pair<unsigned, Bytes>> Runs) {
  Bytes Data(Size, '\0'), Mask(Size, '\0');
  for (const auto &[Offset, Run] : Runs) {
    Data.replace(Offset, Run.size(), Run);
    Mask.replace(Offset, Run.size(), Run.size(), char(1));
  }
  return Data + Mask;
}

// One team of two threads, 64-byte objects, three per thread, 16 argument
// bytes.
static Bytes expectedRecord() {
  Bytes B;
  put(B, 0x494750554F424A31ULL, 8); // Magic.
  put(B, 64, 8);                    // ObjectBytes.
  // Version, teams in X, Y and Z, threads in X, Y and Z, objects per thread.
  for (uint32_t V : {16, 1, 1, 1, 2, 1, 1, 3})
    put(B, V, 4);
  put(B, 5, 8);                  // Seed.
  put(B, uint64_t(-3), 8);       // IntMin.
  put(B, 20, 8);                 // IntMax.
  put(B, 0xc030000000000000, 8); // FloatMin, -16.0.
  put(B, 0x4030000000000000, 8); // FloatMax, 16.0.
  put(B, 0, 4);                  // GlobalCount: none.
  put(B, 0, 4);                  // Reserved.
  // Thread 0: two objects, so one relation: {owner 0, field 0} -> {target 1,
  // offset 0}, first read as a generic pointer (kind 4). The same row
  // describes object 1: Live and Base zero, capacity 64. The table's other row
  // is unused. A 48-byte header and two 32-byte rows need no padding.
  putSliceHeader(B, 2);
  for (uint32_t V : {0, 0, 1, 0, 4, 0, 0, 64, 0, 0, 0, 0, 0, 0, 0, 0})
    put(B, V, 4);
  // Thread 1: one object, so no row is used.
  putSliceHeader(B, 1);
  B += Bytes(64, '\0');
  // The pool: thread 0's object 0 in 16 bytes, its object 1 in 64, then
  // thread 1's object 0 in 16. Seed 5 and integers -3 to 20 give thread 0 the
  // values 0 and 14 at 8..14 of object 0, 13 at object 1's offset 0 (later
  // overwritten), and 4.875 at its offset 16; its write-before-read bytes at 8
  // are not input. Thread 1 has one input byte.
  B += pool(96, {{8, Bytes("\0\0\0\0\x0e\0", 6)},
                 {16, Bytes("\x0d\0\0\0", 4)},
                 {32, Bytes("\0\0\0\0\0\x80\x13\x40", 8)},
                 {80, Bytes("\x2a", 1)}});
  return B;
}

// Offsets of fields in expectedRecord().
enum : size_t {
  ObjectBytesAt = 8,
  VersionAt = 16,
  NumTeamsAt = 20,
  NumThreadsAt = 32,
  IntMinAt = 56,
  IntMaxAt = 64,
  FloatMinAt = 72,
  FloatMaxAt = 80,
  GlobalCountAt = 88,
  HeaderReservedAt = 92,
  Slice0At = 96,
  ErrorAt = Slice0At + 4,
  ObjectCountAt = Slice0At + 8,
  ResultKindAt = Slice0At + 12,
  ArgumentBytesAt = Slice0At + 16,
  ResultBitsAt = Slice0At + 24,
  ResultHighAt = Slice0At + 32,
  ArgumentBaseAt = Slice0At + 40,
  OwnerAt = Slice0At + 48,
  FieldAt = OwnerAt + 4,
  TargetAt = OwnerAt + 8,
  TargetOffsetAt = OwnerAt + 12,
  KindAt = OwnerAt + 16,
  LiveAt = OwnerAt + 20,
  BaseAt = OwnerAt + 24,
  CapacityAt = OwnerAt + 28,
  Relation1At = OwnerAt + 32,
  Slice1At = Slice0At + 112,
  Thread1ObjectCountAt = Slice1At + 8,
  PoolAt = Slice1At + 112,
  UsedBytes = 96,
  Object0At = PoolAt,
  Object0MaskAt = PoolAt + UsedBytes,
  Object1At = PoolAt + 16,
  Thread1Object0At = PoolAt + 80,
  RecordSize = PoolAt + 2 * UsedBytes,
};

static std::string Path;

static Bytes readFile(const std::string &Name) {
  std::ifstream In(Name, std::ios::binary);
  return Bytes((std::istreambuf_iterator<char>(In)), {});
}

static void writeFile(const std::string &Name, const Bytes &B) {
  std::ofstream Out(Name, std::ios::binary);
  Out.write(B.data(), B.size());
}

static const InputGenGPUFactoryHeader *headerOf(const Factory &F) {
  return reinterpret_cast<const InputGenGPUFactoryHeader *>(F.data());
}

static InputGenGPUFactorySliceHeader *sliceHeader(Factory &F, uint32_t Thread) {
  const InputGenGPUFactoryHeader *Layout = headerOf(F);
  return reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() + inputgenGPUSliceOffset(Layout->ObjectsPerThread, Thread));
}

static Factory generate() {
  auto G = createGenerationFactory(
      {1, 2, 64, 3, /*Seed=*/5, /*IntMin=*/-3, /*IntMax=*/20});
  assert(G);
  Factory F = std::move(G).value();
  // The host only runs as thread 0.
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  auto Load = [](void *P, int Size, int Kind) {
    return __ig_pre_load(P, 0, Size, Size, Kind, INT64_MIN, INT64_MAX);
  };
  void *Target = *static_cast<void **>(Load(A, 8, INPUTGEN_GPU_VALUE_POINTER));
  Load(A + 8, 4, INPUTGEN_GPU_VALUE_INTEGER);
  Load(A + 12, 2, INPUTGEN_GPU_VALUE_INTEGER);
  char *O = static_cast<char *>(Target);
  Load(O, 4, INPUTGEN_GPU_VALUE_INTEGER);
  *static_cast<uint32_t *>(__ig_pre_store(O, 0, 4, 4, 1)) = 77;
  *static_cast<uint32_t *>(__ig_pre_store(O + 8, 0, 4, 4, 1)) = 78;
  Load(O + 8, 4, INPUTGEN_GPU_VALUE_INTEGER);
  Load(O + 16, 8, INPUTGEN_GPU_VALUE_DOUBLE);

  // Thread 1 is filled in as the device would have left it: its object 0 at
  // its place in the pool, after thread 0's.
  InputGenGPUFactorySliceHeader *Slice = sliceHeader(F, 1);
  Slice->Prepared = 1;
  Slice->ObjectCount = 1;
  Slice->ArgumentBytes = 16;
  Slice->ArgumentBase = 64;
  char *Data = objectData(F.data(), 1, 0);
  Data[2 * maskDistance(F.data())] = 0x2a;
  Data[maskDistance(F.data())] = INPUTGEN_GPU_BYTE_INPUT;
  return F;
}

static void checkGolden(const Bytes &Expected) {
  Factory F = generate();
  assert(!writeGenerationRecord(Path, F));
  Bytes Actual = readFile(Path);
  if (Actual != Expected) {
    std::printf("golden mismatch: %zu bytes, expected %zu\n", Actual.size(),
                Expected.size());
    for (size_t I = 0; I < std::min(Actual.size(), Expected.size()); ++I)
      if (Actual[I] != Expected[I])
        std::printf("  at %zu: %02x, expected %02x\n", I,
                    uint8_t(Actual[I]), uint8_t(Expected[I]));
  }
  assert(Actual == Expected);
  assert(Expected.size() == RecordSize);
}

static void checkReplayFactory() {
  auto R = createReplayFactory(Path);
  assert(R);
  Factory F = std::move(R).value();
  assert(F.Config.NumTeamsX == 1 && F.Config.NumTeamsY == 1 &&
         F.Config.NumTeamsZ == 1 && F.Config.NumThreadsX == 2 &&
         F.Config.NumThreadsY == 1 && F.Config.NumThreadsZ == 1 &&
         F.Config.ObjectBytes == 64 && F.Config.ObjectsPerThread == 3 &&
         F.Config.Seed == 5 && F.Config.IntMin == -3 && F.Config.IntMax == 20);
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  assert(Header->Mode == INPUTGEN_MODE_REPLAY);
  // The replay's pool holds the recorded objects and nothing more.
  assert(Header->PoolBytes == UsedBytes && maskDistance(F.data()) == UsedBytes);
  assert(Header->NumTeams[0] == 1 && Header->NumTeams[1] == 1 &&
         Header->NumTeams[2] == 1 && Header->NumThreads[0] == 2 &&
         Header->NumThreads[1] == 1 && Header->NumThreads[2] == 1 &&
         Header->NumGPUThreads == 2 && Header->Seed == 5 &&
         Header->IntMin == -3 && Header->IntMax == 20 &&
         Header->FloatMin == -16 && Header->FloatMax == 16);

  InputGenGPUFactorySliceHeader *S0 = sliceHeader(F, 0);
  assert(S0->ObjectCount == 2);
  assert(S0->ArgumentBytes == 16 && S0->Error == 0);
  const char *Base = reinterpret_cast<const char *>(S0);
  auto *Relation = reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(
      Base + sizeof(InputGenGPUFactorySliceHeader));
  assert(Relation->OwnerObject == 0 && Relation->FieldOffset == 0);
  assert(Relation->TargetObject == 1 && Relation->TargetOffset == 0);
  assert(Relation->ValueKind == INPUTGEN_GPU_VALUE_POINTER &&
         Relation->Live == 0);

  assert(Relation->Base == 1 && Relation->Capacity == 64);
  const char *Object0 = objectData(F.data(), 0, 0);
  const char *Mask0 = Object0 + UsedBytes;
  for (int I = 0; I < 16; ++I) {
    bool IsInput = I >= 8 && I < 14;
    assert(Mask0[I] == (IsInput ? INPUTGEN_GPU_BYTE_INPUT : 0));
  }
  assert(Object0[8] == 0 && Object0[12] == 14);
  // The overwritten input keeps the value it had when it was read.
  const char *Object1 = objectData(F.data(), 0, 1);
  assert(Object1 == Object0 + 16);
  assert(Object1[0] == 13 && Object1[UsedBytes] == INPUTGEN_GPU_BYTE_INPUT);
  assert(Object1[UsedBytes + 8] == 0);

  InputGenGPUFactorySliceHeader *S1 = sliceHeader(F, 1);
  assert(S1->ObjectCount == 1);
  const char *Data1 = objectData(F.data(), 1, 0);
  assert(Data1 == Object0 + 80);
  assert(Data1[0] == 0x2a && Data1[UsedBytes] == INPUTGEN_GPU_BYTE_INPUT);
}

// Replay must fail when a thread could not prepare its slice, whatever the reason,
// rather than reading the empty result as success. Otherwise a script checking only
// the exit code would not notice.
static void checkReplayMismatches() {
  // No thread reached the slice, as with a stale image or wrong hardware IDs.
  auto R = createReplayFactory(Path);
  assert(R);
  Factory F = std::move(R).value();
  auto Results = inspectThreadResults(F);
  assert(!Results && Results.error().message() ==
                         "device GPU thread 0 has an invalid factory slice");

  // Thread 0 prepares, and thread 1 is never reached.
  assert(__ig_prepare_thread(F.data(), 16));
  Results = inspectThreadResults(F);
  assert(!Results && Results.error().message() ==
                         "device GPU thread 1 has an invalid factory slice");

  // An image of a different factory version never touches the slice.
  R = createReplayFactory(Path);
  assert(R);
  F = std::move(R).value();
  reinterpret_cast<InputGenGPUFactoryHeader *>(F.data())->Version = 4;
  assert(!__ig_prepare_thread(F.data(), 16));
  assert(!inspectThreadResults(F));

  // One thread, so that the error is what inspection sees. Arguments that do not
  // fit the recorded object size and ones that do are both error 1.
  auto G = createGenerationFactory({1, 1, 16, 2, /*Seed=*/0});
  assert(G);
  Factory One = std::move(G).value();
  assert(__ig_prepare_thread(One.data(), 8));
  std::string Name = Path + ".one";
  assert(!writeGenerationRecord(Name, One));
  for (uint64_t ArgumentBytes : {16, 32}) {
    R = createReplayFactory(Name);
    assert(R);
    F = std::move(R).value();
    assert(!__ig_prepare_thread(F.data(), ArgumentBytes));
    Results = inspectThreadResults(F);
    assert(Results &&
           Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_LAYOUT);
  }

  // A successful void return also has no result, and is not an error.
  R = createReplayFactory(Name);
  assert(R);
  F = std::move(R).value();
  assert(__ig_prepare_thread(F.data(), 8));
  Results = inspectThreadResults(F);
  assert(Results && !Results.value()[0].ErrorCode &&
         Results.value()[0].Kind == ResultKind::None);

  // The result kind is in memory user code shares, so an unknown one is an
  // invalid slice.
  // So is a result that is not in its kind's canonical form: a pointer kind,
  // an unknown kind, an integer whose high word is not its sign, a
  // floating-point value with bits above its width, and void with bits.
  const struct {
    uint64_t Low, High;
    uint32_t Kind;
  } NotCanonical[] = {
      {9, 0, INPUTGEN_GPU_VALUE_POINTER},
      {9, 0, INPUTGEN_GPU_VALUE_GLOBAL_POINTER},
      {9, 0, 8},
      {9, 0, 0x100},
      {9, 1, INPUTGEN_GPU_VALUE_INTEGER},
      {9, UINT64_MAX, INPUTGEN_GPU_VALUE_INTEGER},
      {UINT64_MAX, 0, INPUTGEN_GPU_VALUE_INTEGER},
      {1, 1, INPUTGEN_GPU_VALUE_FLOAT},
      {uint64_t(1) << 32, 0, INPUTGEN_GPU_VALUE_FLOAT},
      {1, 1, INPUTGEN_GPU_VALUE_DOUBLE},
      {1, 1, INPUTGEN_GPU_VALUE_HALF},
      {0x10000, 0, INPUTGEN_GPU_VALUE_HALF},
      {1, 0, 0},
      {0, 1, 0},
  };
  for (const auto &Bad : NotCanonical) {
    __ig_store_result(Bad.Low, Bad.High, Bad.Kind);
    Results = inspectThreadResults(F);
    assert(!Results && Results.error().message() ==
                           "device GPU thread 0 has an invalid factory slice");
  }
  // The canonical forms are accepted, with both words given back.
  const struct {
    uint64_t Low, High;
    uint32_t Kind;
  } Canonical[] = {
      {9, 0, INPUTGEN_GPU_VALUE_INTEGER},
      {uint64_t(-9), UINT64_MAX, INPUTGEN_GPU_VALUE_INTEGER},
      {0xffffffff, 0, INPUTGEN_GPU_VALUE_FLOAT},
      {UINT64_MAX, 0, INPUTGEN_GPU_VALUE_DOUBLE},
      {0xffff, 0, INPUTGEN_GPU_VALUE_HALF},
      {5, UINT64_MAX, INPUTGEN_GPU_VALUE_INTEGER128},
  };
  for (const auto &Good : Canonical) {
    __ig_store_result(Good.Low, Good.High, Good.Kind);
    Results = inspectThreadResults(F);
    assert(Results && uint32_t(Results.value()[0].Kind) == Good.Kind &&
           Results.value()[0].ResultBits[0] == Good.Low &&
           Results.value()[0].ResultBits[1] == Good.High);
  }
}

// A byte's first read decides that it is input, whatever happens to it later.
static void checkInputKept() {
  // A pointer load of bytes already read as an integer has no pointer value,
  // so it is a type error and the field keeps its input.
  // Seed 0 gives the field at 0 the value 5.
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(*static_cast<uint64_t *>(
             __ig_pre_load(A, 0, 8, 8, 1, INT64_MIN, INT64_MAX)) == 5);
  __ig_pre_load(A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX);
  auto *Slice = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() + inputgenGPUSliceOffset(2, 0));
  assert(Slice->Error == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  assert(Slice->ObjectCount == 1 &&
         *reinterpret_cast<uint64_t *>(objectData(F.data(), 0, 0)) == 5);
  std::string Name = Path + ".kept-input";

  // An overwrite the callbacks do not see, as a store through AS1 is.
  G = createGenerationFactory({1, 1, 64, 1, /*Seed=*/0});
  assert(G);
  F = std::move(G).value();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  *static_cast<uint32_t *>(__ig_pre_load(A, 0, 4, 4, 1, INT64_MIN, INT64_MAX)) =
      31;
  assert(!writeGenerationRecord(Name, F));
  auto R = createReplayFactory(Name);
  assert(R);
  F = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(*static_cast<uint32_t *>(
             __ig_pre_load(A, 0, 4, 4, 1, INT64_MIN, INT64_MAX)) == 5);
  assert(!__ig_error_pending());
}

static Bytes with32(Bytes B, size_t At, uint32_t Value) {
  std::memcpy(&B[At], &Value, 4);
  return B;
}

static Bytes with64(Bytes B, size_t At, int64_t Value) {
  std::memcpy(&B[At], &Value, 8);
  return B;
}

static void rejects(const Bytes &B, const char *Message) {
  std::string Name = Path + ".bad";
  writeFile(Name, B);
  auto R = createReplayFactory(Name);
  assert(!R);
  if (R.error().message().find(Message) == std::string::npos) {
    std::printf("expected '%s', got '%s'\n", Message,
                R.error().message().c_str());
    assert(false);
  }
}

static void checkMalformed(const Bytes &Good) {
  const char *Invalid = "invalid InputGen data file";

  rejects(with32(Good, 0, 0x12345678), Invalid);
  rejects(with32(Good, VersionAt, 4), Invalid);
  rejects(with32(Good, VersionAt, 6), Invalid);
  rejects(with32(Good, VersionAt, 7), Invalid);
  rejects(with32(Good, VersionAt, 8), Invalid);
  rejects(with32(Good, VersionAt, 9), Invalid);
  rejects(with32(Good, VersionAt, 10), Invalid);
  rejects(with32(Good, VersionAt, 11), Invalid);
  rejects(with32(Good, VersionAt, 12), Invalid);
  rejects(with32(Good, VersionAt, 13), Invalid);
  rejects(with32(Good, VersionAt, 14), Invalid);
  rejects(with32(Good, VersionAt, 15), Invalid);
  // Globals the file does not hold, and a reserved word that is not zero.
  rejects(with32(Good, GlobalCountAt, 1), Invalid);
  rejects(with32(Good, HeaderReservedAt, 1), Invalid);
  // An integer range whose minimum is above its maximum.
  rejects(with64(Good, IntMinAt, 21), Invalid);
  rejects(with64(Good, IntMaxAt, -4), Invalid);
  // A floating-point range whose minimum is above its maximum, or beyond 2^20:
  // 17.0, and 1e39.
  rejects(with64(Good, FloatMinAt, 0x4031000000000000), Invalid);
  rejects(with64(Good, FloatMaxAt, 0x48078287f49c4a1d), Invalid);
  rejects(Good + "x", Invalid);

  // Geometry and argument size.
  rejects(with32(Good, NumTeamsAt, 0), Invalid);
  // A zero extent in Y or Z, and extents whose product passes 32 bits.
  rejects(with32(Good, NumTeamsAt + 4, 0), Invalid);
  rejects(with32(Good, NumThreadsAt + 8, 0), Invalid);
  rejects(
      with32(with32(Good, NumTeamsAt + 8, 0x10000), NumThreadsAt + 4, 0x10000),
      Invalid);
  rejects(with32(Good, ObjectBytesAt, 7), Invalid);
  // Object sizes are multiples of 16, so 24 is not one.
  rejects(with32(Good, ObjectBytesAt, 24), Invalid);
  rejects(with32(Good, ArgumentBytesAt, 72), Invalid);

  // Object and relation counts.
  rejects(with32(Good, ObjectCountAt, 0), Invalid);
  rejects(with32(Good, ObjectCountAt, 4), Invalid);
  rejects(with32(Good, Thread1ObjectCountAt, 4), Invalid);

  // No thread has run in a recorded slice, so a file cannot claim that one did.
  rejects(with32(Good, Slice0At, 1), Invalid);
  rejects(with32(Good, Slice1At, 1), Invalid);
  rejects(with32(Good, ErrorAt, 2), Invalid);
  rejects(with32(Good, Slice1At + 4, 2), Invalid);
  rejects(with32(Good, ResultKindAt, 1), Invalid);
  rejects(with32(Good, ResultBitsAt, 7), Invalid);
  rejects(with32(Good, ResultHighAt, 7), Invalid);
  rejects(with32(Good, ResultHighAt + 4, 1), Invalid);
  // A record holds no place: the argument base and an object's base are zero.
  rejects(with32(Good, ArgumentBaseAt, 16), Invalid);
  rejects(with32(Good, BaseAt, 1), Invalid);
  // A live object's capacity is a nonzero multiple of 16, and the file holds
  // exactly the objects' data and masks: a larger capacity claims more.
  rejects(with32(Good, CapacityAt, 0), Invalid);
  rejects(with32(Good, CapacityAt, 8), Invalid);
  rejects(with32(Good, CapacityAt, 80), Invalid);
  rejects(with32(Good, CapacityAt, 48), Invalid);

  // Masks: a state records never hold, an unknown one, and input past object
  // 0's arguments (12 of them, so its bytes 12 and 13 cannot be input).
  rejects(with32(Good, Object0MaskAt, 2), Invalid);
  rejects(with32(Good, Object0MaskAt, 4), Invalid);
  rejects(with32(Good, ArgumentBytesAt, 12), Invalid);

  // Relations: owner, field and target, on both sides of each limit.
  rejects(with32(Good, OwnerAt, 2), Invalid);
  rejects(with32(Good, FieldAt, 9), Invalid);
  rejects(with32(Good, FieldAt, 17), Invalid);
  rejects(with32(Good, TargetAt, 2), Invalid);
  rejects(with32(Good, TargetOffsetAt, 65), Invalid);
  std::string Name = Path + ".good";
  writeFile(Name, with32(Good, FieldAt, 8));
  assert(createReplayFactory(Name));
  writeFile(Name, with32(Good, TargetOffsetAt, 64));
  assert(createReplayFactory(Name));
  // A relation's kind is one of the two pointer kinds, and its Live word, the
  // runtime's, is zero.
  for (uint32_t Kind : {0, 1, 3, 6, 0x104})
    rejects(with32(Good, KindAt, Kind), Invalid);
  rejects(with32(Good, LiveAt, 1), Invalid);
  writeFile(Name, with32(Good, KindAt, 5));
  assert(createReplayFactory(Name));

  // Whatever the writer leaves zero is zero: a data byte that is not input, in
  // the arguments, past them and in another object, a table row that is not
  // live, and the same in the second thread.
  for (size_t At :
       {size_t(Object0At + 14), size_t(Object0At + 15), size_t(Object1At + 8),
        size_t(Object1At + 63), size_t(Relation1At), size_t(Relation1At + 28),
        size_t(Slice1At + 48), size_t(Slice1At + 111),
        size_t(Thread1Object0At + 1)}) {
    Bytes Stray = Good;
    Stray[At] = 1;
    rejects(Stray, Invalid);
  }

  // Every truncation is an error, wherever it falls.
  for (size_t Size = 0; Size < Good.size(); ++Size) {
    writeFile(Name, Good.substr(0, Size));
    assert(!createReplayFactory(Name));
  }

  // A file that opens but cannot be read is an error, not an abort.
  auto Directory = createReplayFactory(".");
  assert(!Directory &&
         Directory.error().message() == "failed to read InputGen data");

  // A header claiming an enormous object, with nothing after it, is an error
  // before any factory is allocated; so are slices whose objects need more
  // bytes than the file holds.
  Bytes Huge = Good.substr(0, Slice0At);
  uint64_t HugeObject = 0xfffffff0;
  std::memcpy(&Huge[ObjectBytesAt], &HugeObject, 8);
  rejects(Huge, Invalid);
  rejects(with32(Good.substr(0, PoolAt + UsedBytes), CapacityAt, 0xfffffff0),
          Invalid);
}

// What the program's own code can start from, with no callbacks to check it:
// every recorded pointer field unseen and apart from the others. Checked replay
// takes the other records too, and reports error 5 on the device.
static void checkNativeRecords(const Bytes &Good) {
  std::string Name = Path + ".native";
  auto Native = [&](const Bytes &B) {
    writeFile(Name, B);
    auto R = createReplayFactory(Name);
    assert(R);
    Error Failure = checkNativeReplay(R.value());
    if (Failure)
      assert(Failure.message().find("device GPU thread 0 has a recorded "
                                    "pointer field") != std::string::npos);
    return !Failure;
  };
  assert(Native(Good));
  // The field covers the six input bytes at 8, wholly or in part.
  assert(!Native(with32(Good, FieldAt, 8)));
  assert(!Native(with32(Good, FieldAt, 1)));

  // Thread 0 with a third object of 64 bytes, whose relation's field is in
  // object 1, and the first relation's field moved there too: its bytes from
  // 24 on are unseen. The second field was first read as a global pointer. The
  // new object's bytes follow thread 0's other objects in the data and in the
  // masks.
  auto Pair = [&](uint32_t First, uint32_t Second) {
    Bytes B = with32(with32(Good, ObjectCountAt, 3), OwnerAt, 1);
    B = with32(B, FieldAt, First);
    const uint32_t Relation[] = {1, Second, 2, 0, 5, 0, 0, 64};
    for (size_t I = 0; I < 8; ++I)
      B = with32(B, Relation1At + 4 * I, Relation[I]);
    B.insert(Object0MaskAt + 80, Bytes(64, '\0'));
    B.insert(Object0At + 80, Bytes(64, '\0'));
    return B;
  };
  assert(Native(Pair(24, 32)));
  assert(Native(Pair(32, 24)));
  // The same field twice, and fields that share bytes, either way round.
  assert(!Native(Pair(24, 24)));
  assert(!Native(Pair(24, 28)));
  assert(!Native(Pair(31, 24)));
  // Fields of different owners do not overlap at equal offsets.
  assert(Native(with32(Pair(24, 24), Relation1At, 2)));
}

// Both pointer kinds are recorded, for an odd and an even number of relations:
// every object stays 16-byte aligned, and the record's size is the layout's.
static void checkPointerKinds() {
  for (uint32_t Slots : {3, 4}) {
    auto G = createGenerationFactory({1, 1, 16, Slots});
    assert(G);
    Factory F = std::move(G).value();
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
    for (uint32_t K = 0; K < Slots; ++K)
      assert((objectData(F.data(), 0, K) -
              reinterpret_cast<char *>(F.data())) %
                 16 ==
             0);
    auto Load = [](void *P, int Kind) {
      return *static_cast<char **>(
          __ig_pre_load(P, 0, 8, 8, Kind, INT64_MIN, INT64_MAX));
    };
    char *First = Load(A, INPUTGEN_GPU_VALUE_GLOBAL_POINTER);
    char *Second = Load(First, INPUTGEN_GPU_VALUE_POINTER);
    // A later load of another kind reads the field and changes no relation.
    assert(Load(A, INPUTGEN_GPU_VALUE_POINTER) == First);
    assert(First == objectToken(A, 1) && Second == objectToken(A, 2) &&
           !__ig_error_pending());
    std::string Name = Path + ".kinds";
    assert(!writeGenerationRecord(Name, F));
    Bytes Record = readFile(Name);
    // The record header, then the slice header (48 bytes) and its table,
    // padded to 16, then the data and masks of the three objects: 8 argument
    // bytes in 16, and two objects of 16.
    assert(Record.size() == 96 + ((48 + 32 * (Slots - 1) + 15) & ~15u) +
                                2 * (16 + 2 * 16));
    uint32_t Kinds[2];
    std::memcpy(&Kinds[0], &Record[KindAt], 4);
    std::memcpy(&Kinds[1], &Record[Relation1At + 16], 4);
    assert(Kinds[0] == 5 && Kinds[1] == 4);
    auto R = createReplayFactory(Name);
    assert(R && !checkNativeReplay(R.value()));
  }
}

// A rejected generation neither replaces an existing record nor creates one.
template <typename CorruptFn>
static void rejectedWrite(CorruptFn Corrupt, const char *Message = nullptr) {
  std::string Kept = Path + ".kept", Absent = Path + ".absent";
  writeFile(Kept, "keep");
  std::remove(Absent.c_str());
  Factory F = generate();
  Corrupt(F);
  Error Failure = writeGenerationRecord(Kept, F);
  assert(Failure);
  if (Message)
    assert(Failure.message().find(Message) != std::string::npos);
  assert(readFile(Kept) == "keep");
  assert(writeGenerationRecord(Absent, F));
  assert(!std::ifstream(Absent).good());
}

static void checkRejectedWrites() {
  const char *Reported2 = "device GPU thread 1 reported InputGen factory error 2";
  auto Slice1 = [](Factory &F) { return sliceHeader(F, 1); };

  rejectedWrite([&](Factory &F) { Slice1(F)->Error = 2; }, Reported2);
  // A reported error wins over wrong counts.
  rejectedWrite(
      [&](Factory &F) {
        Slice1(F)->Error = 2;
        Slice1(F)->ObjectCount = 0;
      },
      Reported2);

  // Fields written by the device.
  rejectedWrite([&](Factory &F) { Slice1(F)->Prepared = 0; });
  rejectedWrite([&](Factory &F) { Slice1(F)->ObjectCount = 0; });
  rejectedWrite([&](Factory &F) { Slice1(F)->ObjectCount = 4; });
  rejectedWrite([&](Factory &F) {
    Slice1(F)->ArgumentBytes = 72;
    sliceHeader(F, 0)->ArgumentBytes = 72;
  });

  // A bad relation would make the record unreplayable.
  rejectedWrite(
      [&](Factory &F) {
        char *Base = reinterpret_cast<char *>(sliceHeader(F, 0));
        reinterpret_cast<InputGenGPUFactoryPointerRelation *>(
            Base + sizeof(InputGenGPUFactorySliceHeader))
            ->TargetObject = 2;
      },
      "generated an invalid InputGen record");
  // So would a relation of no pointer kind.
  auto Relation0 = [](Factory &F) {
    return reinterpret_cast<InputGenGPUFactoryPointerRelation *>(
        reinterpret_cast<char *>(sliceHeader(F, 0)) +
        sizeof(InputGenGPUFactorySliceHeader));
  };
  rejectedWrite([&](Factory &F) { Relation0(F)->ValueKind = 1; },
                "generated an invalid InputGen record");
  // A device-written place or size outside the pool, or a size that is no
  // multiple of 16, would make the host read past what it owns.
  const char *Invalid0 = "device GPU thread 0 has an invalid factory slice";
  rejectedWrite(
      [&](Factory &F) { Relation0(F)->Base = headerOf(F)->PoolBytes / 16; },
      Invalid0);
  rejectedWrite([&](Factory &F) { Relation0(F)->Capacity = 8; }, Invalid0);
  rejectedWrite(
      [&](Factory &F) {
        Relation0(F)->Capacity = uint32_t(headerOf(F)->PoolBytes);
      },
      Invalid0);
  rejectedWrite(
      [&](Factory &F) {
        sliceHeader(F, 0)->ArgumentBase = headerOf(F)->PoolBytes;
      },
      Invalid0);
  // Live is runtime state: a run sets it, and the record holds it as zero.
  {
    Factory F = generate();
    Relation0(F)->Live = 1;
    std::string Live = Path + ".live";
    assert(!writeGenerationRecord(Live, F));
    auto Replay = createReplayFactory(Live);
    assert(Replay);
    Factory Recorded = std::move(Replay).value();
    assert(Relation0(Recorded)->Live == 0);
  }
}

// Input globals follow the slices in a record, each once, by name, and after
// the slices in a factory, as a table the setup kernel reads. They change no
// slice: relations, counts and argument bytes stay as they are.
static void checkGlobals() {
  auto Global = [](std::string Name, uint32_t AddressSpace, Bytes Value) {
    InputGlobal G;
    G.Name = Name;
    G.AddressSpace = AddressSpace;
    G.NameHash = inputgenGPUNameHash(Name.data(), Name.size());
    G.Bytes.assign(Value.begin(), Value.end());
    return G;
  };
  std::vector<InputGlobal> Globals = {
      Global("A", 1, Bytes("\x01\x02\x03\x04\x05", 5)),
      Global("Bee", 4, Bytes("abcdefghi", 9))};
  // A pointer relation in thread 0, as in generate().
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/5}, Globals);
  assert(G);
  Factory F = std::move(G).value();
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  // Unchecked until an image's setup kernel compares its globals.
  assert(Header->GlobalCount == 2 &&
         Header->GlobalMismatch == INPUTGEN_GPU_GLOBALS_UNCHECKED);
  // The table, then each global's bytes, 16-byte aligned, after the pool's
  // three regions of 6 objects of 64 bytes.
  uint64_t Section = inputgenGPUGlobalSectionOffset(2, 1, 6 * 64);
  // Two 40-byte entries, then 5 bytes at 80 and 9 bytes at 96, each padded.
  assert(F.size() == Section + 112);
  auto *Table =
      reinterpret_cast<const InputGenGPUFactoryGlobal *>(F.data() + Section);
  assert(Table[0].NameHash == Globals[0].NameHash && Table[0].Size == 5 &&
         Table[0].BytesOffset == 80 && !Table[0].Address &&
         Table[0].AddressSpace == 1 && !Table[0].Reserved);
  assert(Table[1].NameHash == Globals[1].NameHash && Table[1].Size == 9 &&
         Table[1].BytesOffset == 96 && Table[1].AddressSpace == 4);
  assert(!std::memcmp(F.data() + Section + 80, "\x01\x02\x03\x04\x05", 5));
  assert(!std::memcmp(F.data() + Section + 96, "abcdefghi", 9));
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  void *Target = *static_cast<void **>(__ig_pre_load(
      A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
  assert(Target);
  std::string Name = Path + ".globals";
  assert(!writeGenerationRecord(Name, F));

  // The record: no global section changes the slices or the objects, which
  // end where a record without globals ends (the objects: 16 argument bytes
  // and 64), and the globals follow.
  Bytes Record = readFile(Name);
  size_t SlicesEnd = sizeof(InputGenGPUInputFileHeader) +
                     inputgenGPUSliceOffset(2, 1) - inputgenGPUSliceOffset(2, 0) +
                     2 * (16 + 64);
  Bytes Tail;
  put(Tail, 5, 8); // Size.
  put(Tail, 1, 4); // NameBytes.
  put(Tail, 1, 4); // AddressSpace.
  Tail += Bytes("A\0\0\0\0\0\0\0", 8);
  Tail += Bytes("\x01\x02\x03\x04\x05\0\0\0", 8);
  put(Tail, 9, 8);
  put(Tail, 3, 4);
  put(Tail, 4, 4);
  Tail += Bytes("Bee\0\0\0\0\0", 8);
  Tail += Bytes("abcdefghi\0\0\0\0\0\0\0", 16);
  assert(Record.size() == SlicesEnd + Tail.size());
  assert(Record.substr(SlicesEnd) == Tail);
  assert(Record[GlobalCountAt] == 2);

  // Read back: the same globals, the same relation, the same table.
  auto R = createReplayFactory(Name);
  assert(R);
  Factory Replay = std::move(R).value();
  assert(Replay.Globals.size() == 2 && Replay.Globals[0].Name == "A" &&
         Replay.Globals[0].Bytes == Globals[0].Bytes &&
         Replay.Globals[1].Name == "Bee" &&
         Replay.Globals[1].AddressSpace == 4 &&
         Replay.Globals[1].NameHash == Globals[1].NameHash);
  // The replay's pool holds the two objects only, so its section is earlier.
  uint64_t ReplaySection = inputgenGPUGlobalSectionOffset(2, 1, 16 + 64);
  assert(Replay.size() == ReplaySection + F.size() - Section);
  assert(!std::memcmp(Replay.data() + ReplaySection, F.data() + Section,
                      F.size() - Section));
  Section = ReplaySection;
  auto *Slice = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      Replay.data() + inputgenGPUSliceOffset(2, 0));
  auto *Relation = inputgenGPURelations(Slice);
  assert(Slice->ObjectCount == 2 && Slice->ArgumentBytes == 16 &&
         Relation->OwnerObject == 0 && Relation->TargetObject == 1);

  // The setup's outcome: addresses as published, or the first global the
  // image lacks, by name, or one more global in the image.
  auto *ReplayHeader =
      reinterpret_cast<InputGenGPUFactoryHeader *>(Replay.data());
  // An image that never checked the globals.
  auto Addresses = inspectGlobalSetup(Replay);
  assert(!Addresses &&
         Addresses.error().message().find("'A'") != std::string::npos);
  ReplayHeader->GlobalMismatch = 0;
  Addresses = inspectGlobalSetup(Replay);
  assert(Addresses && Addresses.value() == std::vector<uint64_t>({0, 0}));
  auto *Published =
      reinterpret_cast<InputGenGPUFactoryGlobal *>(Replay.data() + Section);
  Published[0].Address = 0x1000;
  Addresses = inspectGlobalSetup(Replay);
  assert(Addresses && Addresses.value() == std::vector<uint64_t>({0x1000, 0}));
  ReplayHeader->GlobalMismatch = 2;
  Addresses = inspectGlobalSetup(Replay);
  assert(!Addresses && Addresses.error().message().find("'Bee' of 9 bytes") !=
                           std::string::npos);
  ReplayHeader->GlobalMismatch = 3;
  assert(!inspectGlobalSetup(Replay));

  // Malformed global sections.
  const char *Invalid = "invalid InputGen data file";
  size_t First = SlicesEnd;
  rejects(Record + "x", Invalid);
  rejects(Record.substr(0, Record.size() - 1), Invalid);
  rejects(Record.substr(0, SlicesEnd), Invalid);      // globals missing
  rejects(with32(Record, GlobalCountAt, 3), Invalid); // one more claimed
  rejects(with64(Record, First, 0), Invalid);         // size 0
  rejects(with64(Record, First, uint64_t(1) << 40), Invalid);
  rejects(with32(Record, First + 8, 0), Invalid);               // no name
  rejects(with32(Record, First + 12, 3), Invalid);              // AS3
  rejects(with32(Record, First + 16 + 1, 1), Invalid);          // name padding
  rejects(with32(Record, First + 24 + 4, 0x01000000), Invalid); // padding
  Bytes Same = Record;
  Same.replace(First + 32 + 16, 3, "A\0\0", 3);      // "Bee" becomes "A".
  rejects(with32(Same, First + 32 + 8, 1), Invalid); // two globals named A

  // Globals that cannot go in a factory.
  assert(!createGenerationFactory({1, 1, 64, 2}, {Globals[0], Globals[0]}));
  InputGlobal Empty = Globals[0];
  Empty.Bytes.clear();
  assert(!createGenerationFactory({1, 1, 64, 2}, {Empty}));
  InputGlobal WrongHash = Globals[0];
  WrongHash.NameHash ^= 1;
  assert(!createGenerationFactory({1, 1, 64, 2}, {WrongHash}));
}

int main(int, char **Argv) {
  Path = Argv[1];
  Bytes Expected = expectedRecord();
  checkGolden(Expected);
  checkReplayFactory();
  checkReplayMismatches();
  checkInputKept();
  checkMalformed(Expected);
  checkNativeRecords(Expected);
  checkPointerKinds();
  checkRejectedWrites();
  checkGlobals();
  return 0;
}
