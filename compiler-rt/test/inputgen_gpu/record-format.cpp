// Pin the exact bytes of a version 19 record, with and without input globals,
// strict parsing of malformed records, the bound on what a record may make a
// replay allocate, and that a rejected generation never touches the output
// file. The expected bytes are spelled out rather than built from the shared
// structs, so that this notices a format change those structs would hide.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c \
// RUN:   %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.runtime.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include \
// RUN:   -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp \
// RUN:   %s %t.runtime.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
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

static void put(Bytes &B, uint64_t Value, unsigned Size) {
  for (unsigned I = 0; I < Size; ++I)
    B.push_back(char(Value >> (8 * I)));
}

// One recorded object: its capacity and its extent, then that many bytes of
// data and of mask, where Runs gives each stretch of recorded bytes as
// {offset, bytes, mask}. Bytes that are not recorded are zero in both.
struct Run {
  unsigned Offset;
  Bytes Data;
  char Mask;
};
static Bytes object(size_t Capacity, size_t Extent,
                    std::initializer_list<Run> Runs) {
  Bytes Data(Extent, '\0'), Mask(Extent, '\0');
  for (const Run &R : Runs) {
    Data.replace(R.Offset, R.Data.size(), R.Data);
    Mask.replace(R.Offset, R.Data.size(), R.Data.size(), R.Mask);
  }
  Bytes B;
  put(B, Capacity, 8);
  put(B, Extent, 8);
  return B + Data + Mask;
}

// One team of two threads sharing two 64-byte objects, at most three, 16
// argument bytes. Object 1's values depend on its key, the path from the
// arguments: these are what seed 5 gives.
static constexpr uint32_t Object1Value = 19;
static constexpr uint64_t Object1Double = 0x4002000000000000; // 2.25

static Bytes expectedRecord() {
  Bytes B;
  put(B, 0x494750554F424A31ULL, 8); // Magic.
  put(B, 0, 8);                     // Unused.
  // Version, teams in X, Y and Z, threads in X, Y and Z, objects.
  for (uint32_t V : {19, 1, 1, 1, 2, 1, 1, 2})
    put(B, V, 4);
  put(B, 16, 8);                 // ArgumentBytes.
  put(B, 5, 8);                  // Seed.
  put(B, uint64_t(-3), 8);       // IntMin.
  put(B, 20, 8);                 // IntMax.
  put(B, 0xc030000000000000, 8); // FloatMin, -16.0.
  put(B, 0x4030000000000000, 8); // FloatMax, 16.0.
  put(B, 0, 4);                  // GlobalCount: none.
  put(B, 0, 4);                  // Reserved.
  // One row: {owner 0, field 0} -> {target 1, offset 0}, first read as a
  // generic pointer (kind 4); Live, Key and Reserved zero.
  for (uint32_t V : {0, 0, 1, 0, 4, 0, 0, 0})
    put(B, V, 4);
  // Object 0: seed 5 and integers -3 to 20 give 0 and 14 at 8..13, read as
  // input; its capacity is the reservation of its 16 argument bytes, and its
  // extent 16.
  B += object(16, 16, {{8, Bytes("\0\0\0\0\x0e\0", 6), 1}});
  // Object 1: the input at 0 (later overwritten keeps its first value), the
  // bytes at 8..11 written first (initial value 0, mask 3), and a double at
  // 16; its last decided byte is 23, so its capacity and extent are 32.
  Bytes Value(4, '\0'), Double(8, '\0');
  std::memcpy(&Value[0], &Object1Value, 4);
  std::memcpy(&Double[0], &Object1Double, 8);
  B += object(32, 32, {{0, Value, 1},
                   {8, Bytes("\0\0\0\0", 4), 3},
                   {16, Double, 1}});
  return B;
}

// Offsets of fields in expectedRecord().
enum : size_t {
  UnusedAt = 8,
  VersionAt = 16,
  NumTeamsAt = 20,
  NumThreadsAt = 32,
  ObjectCountAt = 44,
  ArgumentBytesAt = 48,
  IntMinAt = 64,
  IntMaxAt = 72,
  FloatMinAt = 80,
  FloatMaxAt = 88,
  GlobalCountAt = 96,
  HeaderReservedAt = 100,
  OwnerAt = 104,
  FieldAt = OwnerAt + 4,
  TargetAt = OwnerAt + 8,
  TargetOffsetAt = OwnerAt + 12,
  KindAt = OwnerAt + 16,
  LiveAt = OwnerAt + 20,
  KeyAt = OwnerAt + 24,
  RowReservedAt = OwnerAt + 28,
  Object0CapacityAt = 136,
  Object0ExtentAt = 144,
  Object0At = 152,
  Object0MaskAt = 168,
  Object1CapacityAt = 184,
  Object1ExtentAt = 192,
  Object1At = 200,
  Object1MaskAt = 232,
  RecordSize = 264,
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

static void *load(void *P, int Size, int Kind) {
  return __ig_pre_load(P, 0, Size, Size, Kind, INT64_MIN, INT64_MAX);
}

static Factory generate() {
  auto G = createGenerationFactory(
      {1, 2, 64, 3, /*Seed=*/5, /*IntMin=*/-3, /*IntMax=*/20});
  assert(G);
  Factory F = std::move(G).value();
  // The host runs as thread 0; thread 1 is marked as the device would have
  // left it, having started and shared the objects.
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *O = *static_cast<char **>(load(A, 8, INPUTGEN_GPU_VALUE_POINTER));
  load(A + 8, 4, INPUTGEN_GPU_VALUE_INTEGER);
  load(A + 12, 2, INPUTGEN_GPU_VALUE_INTEGER);
  load(O, 4, INPUTGEN_GPU_VALUE_INTEGER);
  *static_cast<uint32_t *>(__ig_pre_store(O, 0, 4, 4, 1)) = 77;
  *static_cast<uint32_t *>(__ig_pre_store(O + 8, 0, 4, 4, 1)) = 78;
  load(O + 8, 4, INPUTGEN_GPU_VALUE_INTEGER);
  load(O + 16, 8, INPUTGEN_GPU_VALUE_DOUBLE);
  slot(F, 1)->Prepared = 1;
  assert(!__ig_error_pending());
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
  // A replay adds no object; its first capacity is the arguments'
  // reservation.
  assert(F.Config.NumTeamsX == 1 && F.Config.NumThreadsX == 2 &&
         F.Config.ObjectBytes == 16 && F.Config.MaxObjects == 2 &&
         F.Config.Seed == 5 && F.Config.IntMin == -3 && F.Config.IntMax == 20);
  const InputGenGPUFactoryHeader *Header = header(F);
  assert(Header->Mode == INPUTGEN_MODE_REPLAY && Header->NumGPUThreads == 2);
  // The replay's pool holds the recorded objects and nothing more: object 0
  // in 16 bytes for its 16 bytes of arguments, object 1 in its capacity, 32.
  assert(Header->PoolBytes == 48 && Header->ArgumentReservation == 16);
  assert(objectCount(F) == 2 && launchState(F)->ArgumentBytes == 16 &&
         launchError(F) == 0);
  const InputGenGPUFactoryPointerRelation *Row = relations(F);
  assert(Row->OwnerObject == 0 && Row->FieldOffset == 0 &&
         Row->TargetObject == 1 && Row->TargetOffset == 0 &&
         Row->ValueKind == INPUTGEN_GPU_VALUE_POINTER && !Row->Live);
  const uint8_t *Object0 = objectData(F, 0);
  for (int I = 0; I < 16; ++I)
    assert(Object0[48 + I] == (I >= 8 && I < 14 ? INPUTGEN_GPU_BYTE_INPUT : 0));
  assert(Object0[8] == 0 && Object0[12] == 14);
  const uint8_t *Object1 = objectData(F, 1);
  assert(Object1 == Object0 + 16);
  uint32_t Value;
  std::memcpy(&Value, Object1, 4);
  assert(Value == Object1Value && Object1[48] == INPUTGEN_GPU_BYTE_INPUT);
  assert(Object1[8] == 0 && Object1[48 + 8] == INPUTGEN_GPU_BYTE_WRITTEN);
  assert(Object1[48 + 24] == 0);
}

// Replay fails when a thread could not prepare its slot, whatever the reason,
// rather than reading the empty result as success.
static void checkReplayMismatches() {
  auto R = createReplayFactory(Path);
  assert(R);
  Factory F = std::move(R).value();
  auto Results = inspectThreadResults(F);
  assert(!Results && Results.error().message() ==
                         "device GPU thread 0 has an invalid factory slice");
  assert(__ig_prepare_thread(F.data(), 16));
  Results = inspectThreadResults(F);
  assert(!Results && Results.error().message() ==
                         "device GPU thread 1 has an invalid factory slice");

  // An image of a different factory version never touches the slot.
  R = createReplayFactory(Path);
  assert(R);
  F = std::move(R).value();
  reinterpret_cast<InputGenGPUFactoryHeader *>(F.data())->Version = 4;
  assert(!__ig_prepare_thread(F.data(), 16));
  assert(!inspectThreadResults(F));

  // Arguments other than the recorded ones are error 1, whether or not they
  // fit object 0's reservation.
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

  // A successful void return has no result, and is not an error; results not
  // in their kind's canonical form are an invalid slot.
  R = createReplayFactory(Name);
  assert(R);
  F = std::move(R).value();
  assert(__ig_prepare_thread(F.data(), 8));
  Results = inspectThreadResults(F);
  assert(Results && !Results.value()[0].ErrorCode &&
         Results.value()[0].Kind == ResultKind::None);
  const struct {
    uint64_t Low, High;
    uint32_t Kind;
  } NotCanonical[] = {
      {9, 0, INPUTGEN_GPU_VALUE_POINTER}, {9, 0, 8},
      {9, 1, INPUTGEN_GPU_VALUE_INTEGER}, {1, 1, INPUTGEN_GPU_VALUE_FLOAT},
      {0x10000, 0, INPUTGEN_GPU_VALUE_HALF}, {1, 0, 0}};
  for (const auto &Bad : NotCanonical) {
    __ig_store_result(Bad.Low, Bad.High, Bad.Kind);
    assert(!inspectThreadResults(F));
  }
  __ig_store_result(5, UINT64_MAX, INPUTGEN_GPU_VALUE_INTEGER128);
  Results = inspectThreadResults(F);
  assert(Results && Results.value()[0].ResultBits[1] == UINT64_MAX);
}

// A byte's first read decides that it is input, whatever happens to it later.
static void checkInputKept() {
  // A pointer load of bytes already read as an integer has no pointer value.
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  uint64_t First = *static_cast<uint64_t *>(load(A, 8, 1));
  load(A, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE &&
         objectCount(F) == 1);
  uint64_t Kept;
  std::memcpy(&Kept, objectData(F, 0), 8);
  assert(Kept == First);

  // An overwrite the callbacks do not see, as a store through AS1 is.
  std::string Name = Path + ".kept-input";
  G = createGenerationFactory({1, 1, 64, 1, /*Seed=*/0});
  assert(G);
  F = std::move(G).value();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  uint32_t *P = static_cast<uint32_t *>(load(A, 4, 1));
  uint32_t Input = *P;
  *P = 31;
  assert(!writeGenerationRecord(Name, F));
  auto R = createReplayFactory(Name);
  assert(R);
  F = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(*static_cast<uint32_t *>(load(A, 4, 1)) == Input);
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

static bool accepted(const Bytes &B) {
  std::string Name = Path + ".good";
  writeFile(Name, B);
  return bool(createReplayFactory(Name));
}

static void checkMalformed(const Bytes &Good) {
  const char *Invalid = "invalid InputGen data file";
  assert(accepted(Good));

  // Header: magic, every older version, globals that do not follow, nonzero
  // padding, ranges, trailing bytes.
  rejects(with32(Good, 0, 0x12345678), Invalid);
  for (uint32_t Version = 4; Version < 19; ++Version)
    rejects(with32(Good, VersionAt, Version), Invalid);
  rejects(with32(Good, GlobalCountAt, 1), Invalid);
  rejects(with32(Good, HeaderReservedAt, 1), Invalid);
  rejects(with64(Good, IntMinAt, 21), Invalid);
  rejects(with64(Good, IntMaxAt, -4), Invalid);
  rejects(with64(Good, FloatMinAt, 0x4031000000000000), Invalid);
  rejects(with64(Good, FloatMaxAt, 0x48078287f49c4a1d), Invalid);
  rejects(Good + "x", Invalid);

  // Geometry and sizes: a zero extent, a thread count past 32 bits, object
  // sizes that are not multiples of 16, arguments past an object, object
  // counts of 0, past the rows the file holds, or past 2^26.
  rejects(with32(Good, NumTeamsAt, 0), Invalid);
  rejects(with32(Good, NumThreadsAt + 8, 0), Invalid);
  rejects(
      with32(with32(Good, NumTeamsAt + 8, 0x10000), NumThreadsAt + 4, 0x10000),
      Invalid);
  // 2^30 threads fit 32 bits, but their result slots would take 32 GiB: the
  // larger of the largest pool and its default, 500 MiB, bounds them too.
  rejects(with32(with32(Good, NumTeamsAt, 0x4000), NumThreadsAt, 0x10000),
          "bytes of result slots and object tables, more than 524288000 bytes");
  // The header's old object size is unused and must be zero.
  rejects(with32(Good, UnusedAt, 64), Invalid);
  rejects(with32(Good, ArgumentBytesAt, 72), Invalid);
  rejects(with32(Good, ObjectCountAt, 0), Invalid);
  rejects(with32(Good, ObjectCountAt, 3), Invalid);
  rejects(with32(Good, ObjectCountAt, (1u << 26) + 1), Invalid);

  // The row: objects, offsets and kinds in range, the runtime's words zero.
  rejects(with32(Good, OwnerAt, 2), Invalid);
  rejects(with32(Good, FieldAt, 9), Invalid);
  rejects(with32(Good, FieldAt, 17), Invalid);
  rejects(with32(Good, TargetAt, 2), Invalid);
  rejects(with32(Good, TargetOffsetAt, 33), Invalid);
  assert(accepted(with32(Good, FieldAt, 8)));
  assert(accepted(with32(Good, TargetOffsetAt, 32)));
  for (uint32_t Kind : {0, 1, 3, 6, 0x104})
    rejects(with32(Good, KindAt, Kind), Invalid);
  assert(accepted(with32(Good, KindAt, 5)));
  // A by-value argument's pointer is in object 0, the arguments, only.
  assert(accepted(with32(Good, KindAt, 8)));
  assert(accepted(with32(Good, OwnerAt, 1)));
  rejects(with32(with32(Good, KindAt, 8), OwnerAt, 1), Invalid);
  rejects(with32(Good, LiveAt, 1), Invalid);
  rejects(with32(Good, KeyAt, 1), Invalid);
  rejects(with32(Good, RowReservedAt, 1), Invalid);
  // A relation back to object 0 is accepted, leaving object 1 no relation.
  assert(accepted(with32(Good, TargetAt, 0)));

  // Capacities: object 0's must be its arguments' reservation; another
  // object's a nonzero multiple of 16, no smaller than its extent, and no
  // larger than a token reaches, whatever the largest pool.
  rejects(with32(Good, Object0CapacityAt, 32), Invalid);
  rejects(with32(Good, Object1CapacityAt, 0), Invalid);
  rejects(with32(Good, Object1CapacityAt, 17), Invalid);
  rejects(with32(Good, Object1CapacityAt, 40), Invalid);
  rejects(with32(Good, Object1CapacityAt, 16), Invalid);
  assert(accepted(with32(Good, Object1CapacityAt, 48)));
  {
    std::string Sparse = Path + ".sparse";
    writeFile(Sparse, with64(Good, Object1CapacityAt, int64_t(1) << 32));
    auto R = createReplayFactory(Sparse, (uint64_t(1) << 32) + 16);
    assert(!R && R.error().message().find(Invalid) != std::string::npos);
  }

  // Objects: extents that are not multiples of 16, past object 0's
  // reservation or an object's capacity; input past the argument bytes; mask
  // states a record never holds; data where nothing is recorded.
  rejects(with32(Good, Object0ExtentAt, 8), Invalid);
  rejects(with32(Good, Object0ExtentAt, 32), Invalid);
  rejects(with32(Good, Object1ExtentAt, 80), Invalid);
  rejects(with32(Good, Object1ExtentAt, 48), Invalid);
  rejects(with32(Good, ArgumentBytesAt, 12), Invalid);
  for (char Mask : {char(INPUTGEN_GPU_BYTE_NOT_INPUT), char(4)}) {
    Bytes Bad = Good;
    Bad[Object0MaskAt + 8] = Mask;
    rejects(Bad, Invalid);
  }
  for (size_t At : {size_t(Object0At + 14), size_t(Object0At + 15),
                    size_t(Object1At + 4), size_t(Object1At + 31)}) {
    Bytes Stray = Good;
    Stray[At] = 1;
    rejects(Stray, Invalid);
  }
  // A write-first byte starts at 0.
  Bytes Written = Good;
  Written[Object1At + 8] = 7;
  rejects(Written, Invalid);
  // An extent ending on a block with nothing recorded is not one the writer
  // writes.
  {
    Bytes Padded =
        with32(with32(Good, Object1CapacityAt, 48), Object1ExtentAt, 48);
    Padded.insert(Object1MaskAt + 32, Bytes(16, '\0'));
    Padded.insert(Object1At + 32, Bytes(16, '\0'));
    rejects(Padded, Invalid);
  }

  // Every truncation.
  std::string Name = Path + ".cut";
  for (size_t Size = 0; Size < Good.size(); ++Size) {
    writeFile(Name, Good.substr(0, Size));
    assert(!createReplayFactory(Name));
  }
  auto Directory = createReplayFactory(".");
  assert(!Directory &&
         Directory.error().message() == "failed to read InputGen data");

  // What a record may make a replay allocate: the recorded objects' pool, at
  // most the replay's largest pool, whatever the file's size, even when each
  // object's capacity fits it alone. A record of many threads is no larger
  // than one of a few.
  writeFile(Name, Good);
  auto Small = createReplayFactory(Name, 32);
  assert(!Small && Small.error().message().find(
                       "its objects need a pool of 48 bytes, more than the "
                       "largest pool, 32 bytes; raise --max-pool-bytes") !=
                       std::string::npos);
  assert(createReplayFactory(Name, 48));
  rejects(with64(Good, Object1CapacityAt, 0xfffffff0),
          "raise --max-pool-bytes");
  assert(accepted(
      with32(with32(Good, NumTeamsAt, 256), NumThreadsAt, 1024)));
}

// Object 0's extent is bounded by its reservation, not by its argument bytes:
// input at the last of eight argument bytes records a 16-byte extent.
static void checkShortArguments() {
  auto G = createGenerationFactory({1, 1, 64, 1, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  load(A + 7, 1, INPUTGEN_GPU_VALUE_INTEGER);
  std::string Name = Path + ".short";
  assert(!writeGenerationRecord(Name, F));
  Bytes B = readFile(Name);
  // No row: object 0's capacity and extent follow the 104-byte header.
  uint64_t Sizes[2];
  std::memcpy(Sizes, &B[104], 16);
  assert(Sizes[0] == 16 && Sizes[1] == 16 && createReplayFactory(Name));
}

// What the program's own code can start from, with no callbacks to check it:
// every recorded pointer field unseen and apart from the others.
static void checkNativeRecords(const Bytes &Good) {
  std::string Name = Path + ".native";
  auto Native = [&](const Bytes &B) {
    writeFile(Name, B);
    auto R = createReplayFactory(Name);
    assert(R);
    Error Failure = checkNativeReplay(R.value());
    if (Failure)
      assert(Failure.message().find("pointer field that is also scalar input "
                                    "or overlaps another") !=
             std::string::npos);
    return !Failure;
  };
  assert(Native(Good));
  assert(!Native(with32(Good, FieldAt, 8)));
  assert(!Native(with32(Good, FieldAt, 1)));
  // A record of three objects with a second row {Owner, Field} -> object 2,
  // first read as a global pointer; object 1 has a capacity of 48, and
  // object 2 one of 16 with nothing recorded.
  auto Pair = [&](uint32_t Owner, uint32_t Field) {
    Bytes B = with32(with32(Good, Object1CapacityAt, 48), ObjectCountAt, 3);
    Bytes Row;
    for (uint32_t V : {Owner, Field, 2u, 0u, 5u, 0u, 0u, 0u})
      put(Row, V, 4);
    B.insert(Object0CapacityAt, Row);
    Bytes Object2;
    put(Object2, 16, 8);
    put(Object2, 0, 8);
    return B + Object2;
  };
  assert(Native(Pair(1, 24)));
  assert(Native(Pair(1, 32)));
  // Over object 1's recorded input at 16..23, and over the first row's field.
  assert(!Native(Pair(1, 16)));
  assert(!Native(Pair(1, 20)));
  assert(!Native(Pair(0, 0)));
  assert(!Native(Pair(0, 4)));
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
  rejectedWrite(
      [](Factory &F) { launchState(F)->ErrorWord = uint64_t(1) << 32 | 2; },
      "device GPU thread 1 reported InputGen factory error 2");
  rejectedWrite([](Factory &F) { slot(F, 1)->Prepared = 0; },
                "device GPU thread 1 has an invalid factory slice");
  const char *Invalid = "generated an invalid InputGen record";
  rejectedWrite([](Factory &F) { launchState(F)->ObjectCount = 0; }, Invalid);
  rejectedWrite([](Factory &F) { launchState(F)->ObjectCount = 4; }, Invalid);
  rejectedWrite([](Factory &F) { launchState(F)->ArgumentBytes = 72; },
                Invalid);
  rejectedWrite([](Factory &F) { relations(F)->TargetObject = 2; }, Invalid);
  rejectedWrite([](Factory &F) { relations(F)->ValueKind = 1; }, Invalid);
  rejectedWrite([](Factory &F) { relations(F)->FieldOffset = 9; }, Invalid);
}

// Input globals follow the objects in a record, each once, by name, and the
// pool in a factory, as a table the setup kernel reads.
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
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/5}, Globals);
  assert(G);
  Factory F = std::move(G).value();
  const InputGenGPUFactoryHeader *Header = header(F);
  assert(Header->GlobalCount == 2 &&
         Header->GlobalMismatch == INPUTGEN_GPU_GLOBALS_UNCHECKED);
  // The table, then each global's bytes, 16-byte aligned, after the pool's
  // three regions of 16 objects of 64 bytes.
  uint64_t Section = inputgenGPUGlobalSectionOffset(1, 2, 16 * 64);
  assert(F.size() == Section + 112);
  auto *Table =
      reinterpret_cast<const InputGenGPUFactoryGlobal *>(F.data() + Section);
  assert(Table[0].NameHash == Globals[0].NameHash && Table[0].Size == 5 &&
         Table[0].BytesOffset == 80 && Table[0].AddressSpace == 1);
  assert(Table[1].Size == 9 && Table[1].BytesOffset == 96 &&
         Table[1].AddressSpace == 4);
  assert(!std::memcmp(F.data() + Section + 80, "\x01\x02\x03\x04\x05", 5));
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  load(A, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(!__ig_error_pending());
  std::string Name = Path + ".globals";
  assert(!writeGenerationRecord(Name, F));
  Bytes B = readFile(Name);
  // After the header, the row and the two objects (nothing recorded in
  // either): each global's entry, its name and its bytes, padded to 8.
  Bytes Tail;
  put(Tail, 5, 8);
  put(Tail, 1, 4);
  put(Tail, 1, 4);
  Tail += Bytes("A\0\0\0\0\0\0\0", 8) + Bytes("\x01\x02\x03\x04\x05\0\0\0", 8);
  put(Tail, 9, 8);
  put(Tail, 3, 4);
  put(Tail, 4, 4);
  Tail += Bytes("Bee\0\0\0\0\0", 8) + Bytes("abcdefghi\0\0\0\0\0\0\0", 16);
  assert(B.size() == 104 + 32 + 2 * 16 + Tail.size() &&
         B.substr(B.size() - Tail.size()) == Tail);
  auto R = createReplayFactory(Name);
  assert(R && R.value().Globals.size() == 2 &&
         R.value().Globals[1].Name == "Bee");
  rejects(B.substr(0, B.size() - 1), "invalid InputGen data file");
}

int main(int, char **Argv) {
  Path = Argv[1];
  Bytes Expected = expectedRecord();
  checkGolden(Expected);
  checkReplayFactory();
  checkReplayMismatches();
  checkInputKept();
  checkMalformed(Expected);
  checkShortArguments();
  checkNativeRecords(Expected);
  checkRejectedWrites();
  checkGlobals();
}
