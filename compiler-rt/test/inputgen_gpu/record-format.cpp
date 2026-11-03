// Pin the exact bytes of a version 5 record, strict parsing of malformed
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

// One team of two threads, 64-byte objects, three slots, 16 argument bytes.
static Bytes expectedRecord() {
  Bytes B;
  put(B, 0x494750554F424A31ULL, 8); // Magic.
  put(B, 64, 8);                    // ObjectBytes.
  put(B, 16, 8);                    // ArgumentBytes.
  for (uint32_t V : {5, 1, 2, 3})   // Version, teams, threads, slots.
    put(B, V, 4);
  // Thread 0: two objects, one relation.
  put(B, 2, 4);
  put(B, 1, 4);
  // Object 0: the pointer slot at 0 is excluded, and 8..14 is one run.
  put(B, 1, 4);
  put(B, 8, 4);
  put(B, 6, 4);
  for (int V : {9, 0, 0, 0, 9, 0})
    put(B, V, 1);
  // Object 1: the input at 0 was later overwritten, and 16..24 is a double. The
  // write-before-read bytes at 8 are not input.
  put(B, 2, 4);
  put(B, 0, 4);
  put(B, 4, 4);
  for (int V : {9, 0, 0, 0})
    put(B, V, 1);
  put(B, 16, 4);
  put(B, 8, 4);
  put(B, 0x4022000000000000ULL, 8);
  // Relation: {owner 0, slot 0} -> {target 1, offset 0}.
  for (uint32_t V : {0, 0, 1, 0})
    put(B, V, 4);
  // Thread 1: one object, no relations, one single-byte run.
  put(B, 1, 4);
  put(B, 0, 4);
  put(B, 1, 4);
  put(B, 0, 4);
  put(B, 1, 4);
  put(B, 0x2a, 1);
  return B;
}

// Offsets of fields in expectedRecord().
enum : size_t {
  ObjectBytesAt = 8,
  ArgumentBytesAt = 16,
  VersionAt = 24,
  NumTeamsAt = 28,
  ObjectCountAt = 40,
  RelationCountAt = 44,
  Run0OffsetAt = 52,
  Run0SizeAt = 56,
  Run2OffsetAt = 82,
  OwnerAt = 98,
  SlotAt = 102,
  TargetAt = 106,
  TargetOffsetAt = 110,
  Thread1ObjectCountAt = 114,
  RecordSize = 135,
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

static const char *sliceOf(const InputGenGPUFactoryLayout &Layout,
                           const char *Base, uint32_t Thread) {
  return Base + inputgenGPUSliceOffset(&Layout, Thread);
}

static InputGenGPUFactoryLayout layoutOf(const Factory &F) {
  InputGenGPUFactoryLayout Layout;
  const FactoryConfig &C = F.Config;
  bool Valid = inputgenGPUComputeLayout(C.NumTeams, C.NumThreads, C.ObjectBytes,
                                        C.ObjectsPerThread, &Layout);
  assert(Valid);
  (void)Valid;
  return Layout;
}

static InputGenGPUFactorySliceHeader *sliceHeader(Factory &F, uint32_t Thread) {
  InputGenGPUFactoryLayout Layout = layoutOf(F);
  return reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() + inputgenGPUSliceOffset(&Layout, Thread));
}

static Factory generate() {
  auto G = createGenerationFactory({1, 2, 64, 3});
  assert(G);
  Factory F = std::move(G).value();
  // The host only runs as thread 0.
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  auto Load = [](void *P, int Size, int Kind) {
    return __ig_pre_load(P, 0, Size, Size, Kind);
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

  // Thread 1 is filled in as the device would have left it.
  InputGenGPUFactoryLayout Layout = layoutOf(F);
  InputGenGPUFactorySliceHeader *Slice = sliceHeader(F, 1);
  Slice->Magic = INPUTGEN_GPU_FACTORY_SLICE_MAGIC;
  Slice->Version = INPUTGEN_GPU_FACTORY_VERSION;
  Slice->SliceIndex = 1;
  Slice->ObjectCount = 1;
  Slice->ArgumentBytes = 16;
  char *Data = reinterpret_cast<char *>(Slice) + Layout.ObjectStorageOffset;
  Data[0] = 0x2a;
  Data[Layout.ObjectBytes] = INPUTGEN_GPU_MASK_READ;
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
  assert(F.Config.NumThreads == 2 && F.Config.ObjectBytes == 64 &&
         F.Config.ObjectsPerThread == 3);
  InputGenGPUFactoryLayout Layout = layoutOf(F);
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  assert(Header->Mode == INPUTGEN_MODE_REPLAY);
  assert(Header->ThreadsPerTeam == 2 && Header->NumGPUThreads == 2);

  InputGenGPUFactorySliceHeader *S0 = sliceHeader(F, 0);
  assert(S0->ObjectCount == 2 && S0->RelationCount == 1);
  assert(S0->ArgumentBytes == 16 && S0->Error == 0);
  const char *Base = reinterpret_cast<const char *>(S0);
  auto *Relation = reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(
      Base + Layout.RelationTableOffset);
  assert(Relation->OwnerObject == 0 && Relation->SlotOffset == 0);
  assert(Relation->TargetObject == 1 && Relation->TargetOffset == 0);

  const char *Object0 = Base + inputgenGPUObjectOffset(&Layout, 0);
  const char *Mask0 = Object0 + Layout.ObjectBytes;
  for (int I = 0; I < 16; ++I) {
    bool IsInput = I >= 8 && I < 14;
    assert(Mask0[I] == (IsInput ? INPUTGEN_GPU_MASK_READ : 0));
  }
  assert(Object0[8] == 9 && Object0[12] == 9);
  // The overwritten input keeps the value it had when it was read.
  const char *Object1 = Base + inputgenGPUObjectOffset(&Layout, 1);
  assert(Object1[0] == 9 && Object1[Layout.ObjectBytes] == INPUTGEN_GPU_MASK_READ);
  assert(Object1[Layout.ObjectBytes + 8] == 0);

  InputGenGPUFactorySliceHeader *S1 = sliceHeader(F, 1);
  assert(S1->ObjectCount == 1 && S1->RelationCount == 0);
  const char *Data1 =
      reinterpret_cast<const char *>(S1) + Layout.ObjectStorageOffset;
  assert(Data1[0] == 0x2a && Data1[Layout.ObjectBytes] == INPUTGEN_GPU_MASK_READ);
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
  auto G = createGenerationFactory({1, 1, 16, 2});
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
         !Results.value()[0].ResultSize);
}

static Bytes with32(Bytes B, size_t At, uint32_t Value) {
  std::memcpy(&B[At], &Value, 4);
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
  const char *Relationship = "invalid InputGen pointer relationship";
  const char *Unsupported = "unsupported InputGen data file";

  rejects(with32(Good, 0, 0x12345678), Unsupported);
  rejects(with32(Good, VersionAt, 4), Unsupported);
  rejects(with32(Good, VersionAt, 6), Unsupported);
  rejects(Good + "x", "invalid trailing data");

  // Geometry and argument size.
  rejects(with32(Good, NumTeamsAt, 0), Invalid);
  rejects(with32(Good, ObjectBytesAt, 7), Invalid);
  rejects(with32(Good, ArgumentBytesAt, 72), Invalid);

  // Object and relation counts.
  rejects(with32(with32(Good, ObjectCountAt, 0), RelationCountAt, 0), Invalid);
  rejects(with32(with32(Good, ObjectCountAt, 0), RelationCountAt, 0xffffffff),
          Invalid);
  rejects(with32(with32(Good, ObjectCountAt, 4), RelationCountAt, 3), Invalid);
  rejects(with32(Good, RelationCountAt, 0), Invalid);
  rejects(with32(Good, RelationCountAt, 2), Invalid);
  rejects(with32(Good, Thread1ObjectCountAt, 2), Invalid);

  // Runs: past capacity, starting past capacity, overlapping the previous run.
  rejects(with32(Good, Run0SizeAt, 11), Invalid);
  rejects(with32(Good, Run0OffsetAt, 17), Invalid);
  rejects(with32(Good, Run2OffsetAt, 2), Invalid);

  // Relations: owner, slot and target, on both sides of each limit.
  rejects(with32(Good, OwnerAt, 2), Relationship);
  rejects(with32(Good, SlotAt, 9), Relationship);
  rejects(with32(Good, SlotAt, 17), Relationship);
  rejects(with32(Good, TargetAt, 2), Relationship);
  rejects(with32(Good, TargetOffsetAt, 65), Relationship);
  std::string Name = Path + ".good";
  writeFile(Name, with32(Good, SlotAt, 8));
  assert(createReplayFactory(Name));
  writeFile(Name, with32(Good, TargetOffsetAt, 64));
  assert(createReplayFactory(Name));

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
  // before the factory it describes is allocated.
  Bytes Huge = Good.substr(0, 40);
  uint64_t HugeObject = 0xfffffff8;
  std::memcpy(&Huge[ObjectBytesAt], &HugeObject, 8);
  rejects(Huge, "failed to read InputGen data");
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
  // A reported error wins over a wrong index or wrong counts.
  rejectedWrite(
      [&](Factory &F) {
        Slice1(F)->Error = 2;
        Slice1(F)->SliceIndex = 7;
      },
      Reported2);
  rejectedWrite(
      [&](Factory &F) {
        Slice1(F)->Error = 2;
        Slice1(F)->ObjectCount = 0;
      },
      Reported2);

  // Fields written by the device.
  rejectedWrite([&](Factory &F) { Slice1(F)->Magic = 0; });
  rejectedWrite([&](Factory &F) { Slice1(F)->Version = 4; });
  rejectedWrite([&](Factory &F) { Slice1(F)->SliceIndex = 7; });
  rejectedWrite([&](Factory &F) { Slice1(F)->ObjectCount = 0; });
  rejectedWrite([&](Factory &F) { Slice1(F)->ObjectCount = 4; });
  rejectedWrite([&](Factory &F) { Slice1(F)->RelationCount = 1; });
  rejectedWrite([&](Factory &F) { Slice1(F)->ArgumentBytes = 8; });
  rejectedWrite([&](Factory &F) {
    Slice1(F)->ArgumentBytes = 72;
    sliceHeader(F, 0)->ArgumentBytes = 72;
  });

  // A bad relation would make the record unreplayable.
  rejectedWrite(
      [&](Factory &F) {
        InputGenGPUFactoryLayout Layout = layoutOf(F);
        char *Base = reinterpret_cast<char *>(sliceHeader(F, 0));
        reinterpret_cast<InputGenGPUFactoryPointerRelation *>(
            Base + Layout.RelationTableOffset)
            ->TargetObject = 2;
      },
      "invalid InputGen pointer relationship");
}

int main(int, char **Argv) {
  Path = Argv[1];
  Bytes Expected = expectedRecord();
  checkGolden(Expected);
  checkReplayFactory();
  checkReplayMismatches();
  checkMalformed(Expected);
  checkRejectedWrites();
  return 0;
}
