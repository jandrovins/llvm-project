//===-- InputGenGPUCodec.cpp - InputGen GPU host codec --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "inputgen_gpu/InputGenGPUCodec.h"

#include "../inputgen_gpu_runtime_internal.h"
#include "../inputgen_gpu_value_draw.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <type_traits>
#include <utility>

namespace inputgen_gpu {

static_assert(uint32_t(ResultKind::Integer) == INPUTGEN_GPU_VALUE_INTEGER &&
                  uint32_t(ResultKind::Float) == INPUTGEN_GPU_VALUE_FLOAT &&
                  uint32_t(ResultKind::Double) == INPUTGEN_GPU_VALUE_DOUBLE &&
                  uint32_t(ResultKind::Half) == INPUTGEN_GPU_VALUE_HALF &&
                  uint32_t(ResultKind::Integer128) ==
                      INPUTGEN_GPU_VALUE_INTEGER128,
              "result kinds are the device's value kinds");

namespace {

// Bounds on input globals, which come from an image or a record: a global may
// be large, but not this large, and names and counts this big are broken ones.
constexpr uint64_t MaxGlobalBytes = uint64_t(1) << 30;
constexpr uint32_t MaxNameBytes = 4096;
constexpr uint32_t MaxGlobals = 1 << 16;

uint64_t align16(uint64_t Bytes) { return (Bytes + 15) & ~uint64_t(15); }

struct Extents {
  uint32_t Teams[3];
  uint32_t Threads[3];
};

Extents extents(const FactoryConfig &Config) {
  return {{Config.NumTeamsX, Config.NumTeamsY, Config.NumTeamsZ},
          {Config.NumThreadsX, Config.NumThreadsY, Config.NumThreadsZ}};
}

// The total of a valid geometry, and 0 for an invalid one.
uint32_t numGPUThreads(const FactoryConfig &Config) {
  Extents E = extents(Config);
  return inputgenGPUThreadCount(E.Teams, E.Threads);
}

// The largest pool retry reaches by default, unless the first pool is larger.
constexpr uint64_t DefaultMaxPoolBytes = uint64_t(500) << 20;

// Config with the pool sizes it means. An explicit pool, or the thread count
// times max(ObjectsPerThread, 6) times ObjectBytes; an explicit largest pool,
// or the larger of DefaultMaxPoolBytes and the pool. One isValidGeometry
// rejects when a default overflows.
FactoryConfig withPoolBytes(FactoryConfig Config) {
  if (!Config.PoolBytes) {
    uint64_t Grants = Config.ObjectsPerThread > 6 ? Config.ObjectsPerThread : 6;
    uint64_t PerThread = Config.ObjectBytes > INPUTGEN_GPU_MAX_POOL_BYTES / Grants
                             ? UINT64_MAX
                             : Grants * Config.ObjectBytes;
    uint64_t Threads = numGPUThreads(Config);
    Config.PoolBytes =
        Threads && PerThread <= INPUTGEN_GPU_MAX_POOL_BYTES / Threads
            ? Threads * PerThread
            : UINT64_MAX;
  }
  if (!Config.MaxPoolBytes)
    Config.MaxPoolBytes = Config.PoolBytes > DefaultMaxPoolBytes
                              ? Config.PoolBytes
                              : DefaultMaxPoolBytes;
  return Config;
}

// Geometry comes from the command line and from records. A new object's
// capacity and the pools must be nonzero multiples of 16, so every object stays
// 16-byte aligned; a new object must fit the pool, and the pool its largest
// size, which bases in 16-byte units can reach.
bool isValidGeometry(const FactoryConfig &Config) {
  if (!numGPUThreads(Config) || !Config.ObjectBytes ||
      (Config.ObjectBytes & 15) ||
      Config.ObjectBytes > INPUTGEN_GPU_MAX_OBJECT_BYTES ||
      !Config.ObjectsPerThread || !Config.PoolBytes ||
      (Config.PoolBytes & 15) || (Config.MaxPoolBytes & 15) ||
      Config.ObjectBytes > Config.PoolBytes ||
      Config.PoolBytes > Config.MaxPoolBytes ||
      Config.MaxPoolBytes > INPUTGEN_GPU_MAX_POOL_BYTES)
    return false;
  // The slices, then three regions of the pool, fit 64 bits and the host.
  uint64_t Slices = inputgenGPUSliceOffset(Config.ObjectsPerThread, 0);
  uint64_t SliceBytes = inputgenGPUSliceBytes(Config.ObjectsPerThread);
  uint64_t Threads = numGPUThreads(Config);
  if (Threads > (UINT64_MAX - Slices) / SliceBytes)
    return false;
  Slices += Threads * SliceBytes;
  return Slices <= SIZE_MAX - 3 * Config.PoolBytes;
}

// The device generates multiples of 1/16, exact in a float within 2^20 of zero,
// so the range must lie there and hold one.
bool isValidFloatRange(const FactoryConfig &Config) {
  const double Limit = 1 << 20;
  return Config.FloatMin >= -Limit && Config.FloatMax <= Limit &&
         std::ceil(Config.FloatMin * 16) <= std::floor(Config.FloatMax * 16);
}

uint64_t sliceOffset(const FactoryConfig &Config, uint32_t ThreadIndex) {
  return inputgenGPUSliceOffset(Config.ObjectsPerThread, ThreadIndex);
}

uint64_t poolOffset(const FactoryConfig &Config) {
  return inputgenGPUPoolOffset(Config.ObjectsPerThread, numGPUThreads(Config));
}

// Bytes of all the slices, which is what follows the header in a record.
uint64_t allSlicesBytes(const FactoryConfig &Config) {
  return sliceOffset(Config, numGPUThreads(Config)) - sliceOffset(Config, 0);
}

// The global section: its table, then each global's bytes, 16-byte aligned.
uint64_t globalTableBytes(const std::vector<InputGlobal> &Globals) {
  return align16(Globals.size() * sizeof(InputGenGPUFactoryGlobal));
}

uint64_t globalSectionBytes(const std::vector<InputGlobal> &Globals) {
  uint64_t Bytes = globalTableBytes(Globals);
  for (const InputGlobal &Global : Globals)
    Bytes += align16(Global.Bytes.size());
  return Bytes;
}

uint64_t globalSectionOffset(const FactoryConfig &Config) {
  return inputgenGPUGlobalSectionOffset(
      Config.ObjectsPerThread, numGPUThreads(Config), Config.PoolBytes);
}

// Whether globals from an image's layout or a record can go in a factory:
// bounded, named, of a known address space, and told apart by name and hash.
bool areValidGlobals(const std::vector<InputGlobal> &Globals) {
  if (Globals.size() > MaxGlobals)
    return false;
  std::set<std::string> Names;
  std::set<uint64_t> Hashes;
  for (const InputGlobal &Global : Globals)
    if (Global.Bytes.empty() || Global.Bytes.size() > MaxGlobalBytes ||
        Global.Name.empty() || Global.Name.size() > MaxNameBytes ||
        (Global.AddressSpace != 0 && Global.AddressSpace != 1 &&
         Global.AddressSpace != 4) ||
        Global.NameHash !=
            inputgenGPUNameHash(Global.Name.data(), Global.Name.size()) ||
        !Names.insert(Global.Name).second ||
        !Hashes.insert(Global.NameHash).second)
      return false;
  return true;
}

Factory makeFactory(const FactoryConfig &Config, uint32_t Mode,
                    std::vector<InputGlobal> Globals) {
  Extents E = extents(Config);
  InputGenGPUFactoryHeader Header = {};
  Header.Version = INPUTGEN_GPU_FACTORY_VERSION;
  Header.Mode = Mode;
  std::memcpy(Header.NumTeams, E.Teams, sizeof(E.Teams));
  std::memcpy(Header.NumThreads, E.Threads, sizeof(E.Threads));
  Header.NumGPUThreads = numGPUThreads(Config);
  Header.ObjectsPerThread = Config.ObjectsPerThread;
  Header.ObjectBytes = Config.ObjectBytes;
  Header.PoolBytes = Config.PoolBytes;
  Header.MaxPoolBytes = Config.MaxPoolBytes;
  Header.Seed = Config.Seed;
  Header.IntMin = Config.IntMin;
  Header.IntMax = Config.IntMax;
  Header.FloatMin = Config.FloatMin;
  Header.FloatMax = Config.FloatMax;
  Header.GlobalCount = uint32_t(Globals.size());
  Header.GlobalMismatch = Globals.empty() ? 0 : INPUTGEN_GPU_GLOBALS_UNCHECKED;
  // A generation's pool starts with each thread's object 0.
  if (Mode == INPUTGEN_MODE_GENERATE)
    Header.PoolTop = uint64_t(Header.NumGPUThreads) * Config.ObjectBytes;
  uint64_t Section = globalSectionOffset(Config);
  uint64_t SectionBytes = globalSectionBytes(Globals);
  Factory Value{Config, std::move(Globals),
                std::vector<uint8_t>(Section + SectionBytes)};
  std::memcpy(Value.data(), &Header, sizeof(Header));
  uint64_t BytesOffset = globalTableBytes(Value.Globals);
  for (size_t I = 0; I < Value.Globals.size(); ++I) {
    const InputGlobal &Global = Value.Globals[I];
    InputGenGPUFactoryGlobal Entry = {};
    Entry.NameHash = Global.NameHash;
    Entry.Size = Global.Bytes.size();
    Entry.BytesOffset = BytesOffset;
    Entry.AddressSpace = Global.AddressSpace;
    std::memcpy(Value.data() + Section + I * sizeof(Entry), &Entry,
                sizeof(Entry));
    std::memcpy(Value.data() + Section + BytesOffset, Global.Bytes.data(),
                Global.Bytes.size());
    BytesOffset += align16(Global.Bytes.size());
  }
  return Value;
}

} // namespace

Error checkPointerIds(const FactoryConfig &Config) {
  if ((uint64_t)numGPUThreads(Config) * Config.ObjectsPerThread >
      INPUTGEN_GPU_MAX_OBJECT_SLOTS)
    return Error("too many object slots for the generate image: " +
                 std::to_string((uint64_t)numGPUThreads(Config) *
                                Config.ObjectsPerThread) +
                 " threads times objects per thread, at most " +
                 std::to_string(INPUTGEN_GPU_MAX_OBJECT_SLOTS));
  return Error();
}

Error validateGenerationConfig(const FactoryConfig &Given) {
  FactoryConfig Config = withPoolBytes(Given);
  if (!isValidGeometry(Config))
    return Error("invalid InputGen factory layout");
  if (Config.PoolBytes / Config.ObjectBytes < numGPUThreads(Config))
    return Error("the pool of " + std::to_string(Config.PoolBytes) +
                 " bytes cannot hold the arguments of " +
                 std::to_string(numGPUThreads(Config)) +
                 " threads, one object of " +
                 std::to_string(Config.ObjectBytes) + " bytes each");
  if (Error TooMany = checkPointerIds(Config))
    return TooMany;
  if (Config.IntMin > Config.IntMax)
    return Error("invalid integer range: minimum " +
                 std::to_string(Config.IntMin) + " is above maximum " +
                 std::to_string(Config.IntMax));
  if (!isValidFloatRange(Config))
    return Error("invalid floating-point range: it must lie within -1048576 "
                 "and 1048576 and include a multiple of 1/16");
  return Error();
}

Result<Factory> createGenerationFactory(const FactoryConfig &Config,
                                        std::vector<InputGlobal> Globals) {
  if (Error Invalid = validateGenerationConfig(Config))
    return Invalid;
  if (!areValidGlobals(Globals))
    return Error("invalid input globals");
  return makeFactory(withPoolBytes(Config), INPUTGEN_MODE_GENERATE,
                     std::move(Globals));
}

namespace {

// Offsets on the host come from Factory::Config, never from the header in a
// factory's bytes, which comes back from the device, where user code shares
// that memory.
const InputGenGPUFactorySliceHeader &sliceAt(const Factory &Value,
                                             uint32_t ThreadIndex) {
  return *reinterpret_cast<const InputGenGPUFactorySliceHeader *>(
      Value.data() + sliceOffset(Value.Config, ThreadIndex));
}

// A slice's counts come from a file or from memory user code shares, so check
// them before they index anything.
bool hasValidCounts(const FactoryConfig &Config,
                    const InputGenGPUFactorySliceHeader &Slice) {
  return Slice.ObjectCount && Slice.ObjectCount <= Config.ObjectsPerThread &&
         Slice.ArgumentBytes <= Config.ObjectBytes;
}

// The data of an object of a slice of Value, where the slice's table puts it.
const uint8_t *objectData(const Factory &Value,
                          const InputGenGPUFactorySliceHeader &Slice,
                          uint32_t ObjectIndex) {
  return Value.data() + poolOffset(Value.Config) +
         inputgenGPUObjectBase(&Slice, ObjectIndex);
}

// Whether the device's placement of a slice's live objects, given valid
// counts, keeps every object inside the pool of PoolBytes, so that the host
// reads only the pool. Nothing the program does in the generate image reaches
// the table without error 6, so this guards the host's own reads; the bound
// comes from the host's configuration, never from the factory header.
bool hasValidPlacement(const InputGenGPUFactorySliceHeader &Slice,
                       uint64_t PoolBytes) {
  uint64_t Reservation = inputgenGPUArgumentReservation(Slice.ArgumentBytes);
  if (Slice.ArgumentBase % 16 || Slice.ArgumentBase > PoolBytes ||
      Reservation > PoolBytes - Slice.ArgumentBase)
    return false;
  for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I) {
    const InputGenGPUFactoryPointerRelation &Row = inputgenGPURelations(&Slice)[I];
    uint64_t Base = uint64_t(Row.Base) * 16;
    if (!Row.Capacity || Row.Capacity % 16 || Base > PoolBytes ||
        Row.Capacity > PoolBytes - Base)
      return false;
  }
  return true;
}

// The same for its live relations, given valid counts and capacities.
bool hasValidRelations(const InputGenGPUFactorySliceHeader &Slice) {
  auto *Relations = inputgenGPURelations(&Slice);
  for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I) {
    const InputGenGPUFactoryPointerRelation &Relation = Relations[I];
    if (Relation.OwnerObject >= Slice.ObjectCount ||
        Relation.TargetObject >= Slice.ObjectCount ||
        (Relation.ValueKind != INPUTGEN_GPU_VALUE_POINTER &&
         Relation.ValueKind != INPUTGEN_GPU_VALUE_GLOBAL_POINTER))
      return false;
    uint64_t OwnerCapacity =
        inputgenGPUObjectCapacity(&Slice, Relation.OwnerObject);
    if (Relation.FieldOffset > OwnerCapacity ||
        sizeof(uint64_t) > OwnerCapacity - Relation.FieldOffset ||
        Relation.TargetOffset >
            inputgenGPUObjectCapacity(&Slice, Relation.TargetObject))
      return false;
  }
  return true;
}

bool isZero(const uint8_t *Begin, const uint8_t *End) {
  for (; Begin != End; ++Begin)
    if (*Begin)
      return false;
  return true;
}

// Whether a slice read from a record is one replay can start from, before its
// objects are placed: no thread has run in it yet, its counts and capacities
// are valid, and the runtime's words are zero. Placing the objects from Start
// gives where the next slice's start (inputgenGPUPackObjects), or UINT64_MAX.
uint64_t placeRecordedSlice(const FactoryConfig &Config,
                            InputGenGPUFactorySliceHeader &Slice,
                            uint64_t Start) {
  if (Slice.Prepared || Slice.Error || Slice.ResultKind ||
      Slice.ResultBits[0] || Slice.ResultBits[1] || Slice.ArgumentBase ||
      !hasValidCounts(Config, Slice))
    return UINT64_MAX;
  // Live and Base are the runtime's: a record holds them as zero. So are the
  // table rows that are not live.
  for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I)
    if (inputgenGPURelations(&Slice)[I].Live ||
        inputgenGPURelations(&Slice)[I].Base)
      return UINT64_MAX;
  const auto *Start8 = reinterpret_cast<const uint8_t *>(&Slice);
  if (!isZero(reinterpret_cast<const uint8_t *>(inputgenGPURelations(&Slice) +
                                                Slice.ObjectCount - 1),
              Start8 + inputgenGPUSliceBytes(Config.ObjectsPerThread)))
    return UINT64_MAX;
  uint64_t End = inputgenGPUPackObjects(&Slice, Start);
  if (End == UINT64_MAX || !hasValidRelations(Slice))
    return UINT64_MAX;
  return End;
}

// Whether the recorded bytes of a placed slice's objects mark only input the
// objects can hold, and are zero elsewhere, so that a byte the recording did
// not read is zero whoever wrote the record.
bool hasValidRecordedBytes(const Factory &Value,
                           const InputGenGPUFactorySliceHeader &Slice) {
  for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
       ++ObjectIndex) {
    const uint8_t *Data = objectData(Value, Slice, ObjectIndex);
    const uint8_t *Mask = Data + Value.Config.PoolBytes;
    uint64_t Capacity = inputgenGPUObjectCapacity(&Slice, ObjectIndex);
    uint64_t Bytes = ObjectIndex ? Capacity
                                 : inputgenGPUArgumentReservation(Capacity);
    for (uint64_t Offset = 0; Offset < Bytes; ++Offset) {
      bool IsInput = Mask[Offset] == INPUTGEN_GPU_BYTE_INPUT;
      if (IsInput ? Offset >= Capacity
                  : Mask[Offset] != INPUTGEN_GPU_BYTE_UNSEEN || Data[Offset])
        return false;
    }
  }
  return true;
}

// Whether a device result is in the slice header's canonical form for its
// kind. User code shares this memory, so the kind may be anything.
bool isCanonicalResult(uint32_t Kind, const uint64_t Bits[2]) {
  uint64_t Low = Bits[0], High = Bits[1];
  switch (Kind) {
  case 0:
    return !Low && !High;
  case INPUTGEN_GPU_VALUE_INTEGER:
    return High == (int64_t(Low) < 0 ? UINT64_MAX : 0);
  case INPUTGEN_GPU_VALUE_FLOAT:
    return !High && Low <= UINT32_MAX;
  case INPUTGEN_GPU_VALUE_DOUBLE:
    return !High;
  case INPUTGEN_GPU_VALUE_HALF:
    return !High && Low <= UINT16_MAX;
  case INPUTGEN_GPU_VALUE_INTEGER128:
    return true;
  default:
    return false;
  }
}

Error invalidSlice(uint32_t ThreadIndex) {
  return Error("device GPU thread " + std::to_string(ThreadIndex) +
               " has an invalid factory slice");
}

} // namespace

Result<Factory> createReplayFactory(const std::string &Filename) {
  std::ifstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open replay data file '" + Filename + "'");
  // This form reports a read error in the stream state rather than throwing.
  std::ostringstream Contents;
  Contents << File.rdbuf();
  if (!Contents)
    return Error("failed to read InputGen data");
  const std::string Buffer = Contents.str();

  const Error Invalid("invalid InputGen data file '" + Filename + "'");
  InputGenGPUInputFileHeader Header;
  if (Buffer.size() < sizeof(Header))
    return Invalid;
  std::memcpy(&Header, Buffer.data(), sizeof(Header));
  if (Header.Magic != INPUTGEN_GPU_INPUT_MAGIC ||
      Header.Version != INPUTGEN_GPU_FACTORY_VERSION)
    return Invalid;
  FactoryConfig Config;
  Config.NumTeamsX = Header.NumTeams[0];
  Config.NumTeamsY = Header.NumTeams[1];
  Config.NumTeamsZ = Header.NumTeams[2];
  Config.NumThreadsX = Header.NumThreads[0];
  Config.NumThreadsY = Header.NumThreads[1];
  Config.NumThreadsZ = Header.NumThreads[2];
  Config.ObjectBytes = Header.ObjectBytes;
  // The pool's size comes from the slices below; check the rest first.
  Config.PoolBytes = Config.MaxPoolBytes = Header.ObjectBytes;
  Config.ObjectsPerThread = Header.ObjectsPerThread;
  Config.Seed = Header.Seed;
  Config.IntMin = Header.IntMin;
  Config.IntMax = Header.IntMax;
  Config.FloatMin = Header.FloatMin;
  Config.FloatMax = Header.FloatMax;
  if (!isValidGeometry(Config) || Config.IntMin > Config.IntMax ||
      !isValidFloatRange(Config))
    return Invalid;

  // The slices come first, at a fixed size. Read them, and place their
  // objects, before allocating anything: the pool's size comes from them, so a
  // corrupt record cannot claim more memory than the file holds.
  uint64_t SlicesBytes = allSlicesBytes(Config);
  if (Header.Reserved || Header.GlobalCount > MaxGlobals ||
      Buffer.size() - sizeof(Header) < SlicesBytes)
    return Invalid;
  std::vector<uint8_t> Slices(Buffer.begin() + sizeof(Header),
                              Buffer.begin() + sizeof(Header) + SlicesBytes);
  uint64_t Used = 0;
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    Used = placeRecordedSlice(
        Config,
        *reinterpret_cast<InputGenGPUFactorySliceHeader *>(
            Slices.data() + sliceOffset(Config, ThreadIndex) -
            sliceOffset(Config, 0)),
        Used);
    if (Used == UINT64_MAX)
      return Invalid;
  }
  // The data and the masks of the used pool.
  size_t At = sizeof(Header) + SlicesBytes;
  if ((Buffer.size() - At) / 2 < Used)
    return Invalid;
  size_t DataAt = At;
  At += 2 * Used;
  std::vector<InputGlobal> Globals;
  auto Padded = [](uint64_t Bytes) { return (Bytes + 7) & ~uint64_t(7); };
  auto IsZero = [&](size_t From, size_t To) {
    for (size_t I = From; I < To; ++I)
      if (Buffer[I])
        return false;
    return true;
  };
  for (uint32_t I = 0; I < Header.GlobalCount; ++I) {
    InputGenGPURecordGlobal Entry;
    if (Buffer.size() - At < sizeof(Entry))
      return Invalid;
    std::memcpy(&Entry, Buffer.data() + At, sizeof(Entry));
    At += sizeof(Entry);
    if (!Entry.NameBytes || Entry.NameBytes > MaxNameBytes || !Entry.Size ||
        Entry.Size > MaxGlobalBytes ||
        Buffer.size() - At < Padded(Entry.NameBytes) ||
        !IsZero(At + Entry.NameBytes, At + Padded(Entry.NameBytes)))
      return Invalid;
    InputGlobal Global;
    Global.Name.assign(Buffer.data() + At, Entry.NameBytes);
    At += Padded(Entry.NameBytes);
    if (Global.Name.find('\0') != std::string::npos ||
        Buffer.size() - At < Padded(Entry.Size) ||
        !IsZero(At + Entry.Size, At + Padded(Entry.Size)))
      return Invalid;
    Global.AddressSpace = Entry.AddressSpace;
    Global.NameHash =
        inputgenGPUNameHash(Global.Name.data(), Global.Name.size());
    Global.Bytes.assign(Buffer.data() + At, Buffer.data() + At + Entry.Size);
    At += Padded(Entry.Size);
    Globals.push_back(std::move(Global));
  }
  if (At != Buffer.size() || !areValidGlobals(Globals))
    return Invalid;
  // Replay never grows an object, so the pool is what the objects take.
  Config.PoolBytes = Config.MaxPoolBytes = Used;
  Factory Value = makeFactory(Config, INPUTGEN_MODE_REPLAY, std::move(Globals));
  std::memcpy(Value.data() + sliceOffset(Config, 0), Slices.data(),
              SlicesBytes);
  std::memcpy(Value.data() + poolOffset(Config), Buffer.data() + DataAt, Used);
  std::memcpy(Value.data() + poolOffset(Config) + Used,
              Buffer.data() + DataAt + Used, Used);
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex)
    if (!hasValidRecordedBytes(Value, sliceAt(Value, ThreadIndex)))
      return Invalid;
  return Value;
}

Error checkNativeReplay(const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    if (!hasValidCounts(Config, Slice) || !hasValidRelations(Slice))
      return invalidSlice(ThreadIndex);
    auto *Relations = inputgenGPURelations(&Slice);
    for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I) {
      const InputGenGPUFactoryPointerRelation &Field = Relations[I];
      const uint8_t *Mask = objectData(Value, Slice, Field.OwnerObject) +
                            Config.PoolBytes + Field.FieldOffset;
      bool Usable = true;
      for (uint64_t Byte = 0; Byte < sizeof(uint64_t); ++Byte)
        Usable &= Mask[Byte] == INPUTGEN_GPU_BYTE_UNSEEN;
      for (uint32_t J = 0; J < I; ++J)
        Usable &=
            Relations[J].OwnerObject != Field.OwnerObject ||
            Relations[J].FieldOffset + sizeof(uint64_t) <= Field.FieldOffset ||
            Field.FieldOffset + sizeof(uint64_t) <= Relations[J].FieldOffset;
      if (!Usable)
        return Error("device GPU thread " + std::to_string(ThreadIndex) +
                     " has a recorded pointer field that is also scalar input "
                     "or overlaps another, which only checked replay accepts");
    }
  }
  return Error();
}

Error writeGenerationRecord(const std::string &Filename, const Factory &Value) {
  const FactoryConfig &Config = Value.Config;

  // These fields are in memory user code shares. A reported error wins.
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    if (!Slice.Prepared)
      return invalidSlice(ThreadIndex);
    if (Slice.Error)
      return Error("device GPU thread " + std::to_string(ThreadIndex) +
                   " reported InputGen factory error " +
                   std::to_string(Slice.Error));
    if (!hasValidCounts(Config, Slice) ||
        !hasValidPlacement(Slice, Config.PoolBytes))
      return invalidSlice(ThreadIndex);
  }

  // A record is each slice as replay starts it: zero, apart from the counts,
  // the live relations and capacities; then the data and the masks of every
  // live object, packed slice after slice, each input byte with its mask.
  std::vector<uint8_t> Slices(allSlicesBytes(Config));
  uint64_t Used = 0;
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    // Never write a record that replay would reject.
    if (!hasValidRelations(Slice))
      return Error("generated an invalid InputGen record");
    auto *Recorded = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
        Slices.data() + sliceOffset(Config, ThreadIndex) -
        sliceOffset(Config, 0));
    Recorded->ObjectCount = Slice.ObjectCount;
    Recorded->ArgumentBytes = Slice.ArgumentBytes;
    std::memcpy(inputgenGPURelations(Recorded), inputgenGPURelations(&Slice),
                (Slice.ObjectCount - 1) *
                    sizeof(InputGenGPUFactoryPointerRelation));
    for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I)
      inputgenGPURelations(Recorded)[I].Live = 0;
    // Each object fits the pool, but rows that overlap can pack past the
    // largest pool.
    Used = inputgenGPUPackObjects(Recorded, Used);
    if (Used == UINT64_MAX)
      return Error("generated an invalid InputGen record");
  }
  std::vector<uint8_t> Pool(2 * Used);
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    auto *Recorded = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
        Slices.data() + sliceOffset(Config, ThreadIndex) -
        sliceOffset(Config, 0));
    for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
         ++ObjectIndex) {
      const uint8_t *Mask =
          objectData(Value, Slice, ObjectIndex) + Config.PoolBytes;
      const uint8_t *Input = Mask + Config.PoolBytes;
      uint8_t *RecordedData =
          Pool.data() + inputgenGPUObjectBase(Recorded, ObjectIndex);
      uint8_t *RecordedMask = RecordedData + Used;
      uint64_t Capacity = inputgenGPUObjectCapacity(&Slice, ObjectIndex);
      for (uint64_t Offset = 0; Offset < Capacity; ++Offset) {
        if (Mask[Offset] != INPUTGEN_GPU_BYTE_INPUT)
          continue;
        RecordedData[Offset] = Input[Offset];
        RecordedMask[Offset] = INPUTGEN_GPU_BYTE_INPUT;
      }
    }
    // Replay places the objects again; a record holds no place.
    Recorded->ArgumentBase = 0;
    for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I)
      inputgenGPURelations(Recorded)[I].Base = 0;
  }

  std::ofstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open generated data file '" + Filename + "'");
  Extents E = extents(Config);
  InputGenGPUInputFileHeader Header = {};
  Header.Magic = INPUTGEN_GPU_INPUT_MAGIC;
  Header.ObjectBytes = Config.ObjectBytes;
  Header.Version = INPUTGEN_GPU_FACTORY_VERSION;
  std::memcpy(Header.NumTeams, E.Teams, sizeof(E.Teams));
  std::memcpy(Header.NumThreads, E.Threads, sizeof(E.Threads));
  Header.ObjectsPerThread = Config.ObjectsPerThread;
  Header.Seed = Config.Seed;
  Header.IntMin = Config.IntMin;
  Header.IntMax = Config.IntMax;
  Header.FloatMin = Config.FloatMin;
  Header.FloatMax = Config.FloatMax;
  Header.GlobalCount = uint32_t(Value.Globals.size());
  File.write(reinterpret_cast<const char *>(&Header), sizeof(Header));
  File.write(reinterpret_cast<const char *>(Slices.data()), Slices.size());
  File.write(reinterpret_cast<const char *>(Pool.data()), Pool.size());
  // The input globals, from the host's own copy: the device only reads them.
  const char Zeros[8] = {};
  for (const InputGlobal &Global : Value.Globals) {
    InputGenGPURecordGlobal Entry = {
        Global.Bytes.size(), uint32_t(Global.Name.size()), Global.AddressSpace};
    File.write(reinterpret_cast<const char *>(&Entry), sizeof(Entry));
    File.write(Global.Name.data(), Global.Name.size());
    File.write(Zeros, (8 - Global.Name.size() % 8) % 8);
    File.write(reinterpret_cast<const char *>(Global.Bytes.data()),
               Global.Bytes.size());
    File.write(Zeros, (8 - Global.Bytes.size() % 8) % 8);
  }
  File.close();
  if (!File)
    return Error("failed to write InputGen data");
  return Error();
}

Result<std::vector<uint64_t>> inspectGlobalSetup(const Factory &Value) {
  // The setup kernel wrote the header's GlobalMismatch and the table's
  // addresses; everything else comes from the host's own copy.
  InputGenGPUFactoryHeader Header;
  std::memcpy(&Header, Value.data(), sizeof(Header));
  const std::vector<InputGlobal> &Globals = Value.Globals;
  if (!Globals.empty() &&
      Header.GlobalMismatch == INPUTGEN_GPU_GLOBALS_UNCHECKED)
    return Error("input global '" + Globals[0].Name +
                 "' is not an input global of the image, which has none");
  if (Header.GlobalMismatch > Globals.size())
    return Error("the image has an input global the record does not hold");
  if (Header.GlobalMismatch)
    return Error(
        "input global '" + Globals[Header.GlobalMismatch - 1].Name + "' of " +
        std::to_string(Globals[Header.GlobalMismatch - 1].Bytes.size()) +
        " bytes is not an input global of the image: it is missing, "
        "has another size, has an initializer, or the program writes "
        "it");
  std::vector<uint64_t> Addresses;
  uint64_t Section = globalSectionOffset(Value.Config);
  for (size_t I = 0; I < Globals.size(); ++I) {
    InputGenGPUFactoryGlobal Entry;
    std::memcpy(&Entry, Value.data() + Section + I * sizeof(Entry),
                sizeof(Entry));
    Addresses.push_back(Entry.Address);
  }
  return Addresses;
}

Result<std::vector<ThreadResult>> inspectThreadResults(const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  std::vector<ThreadResult> Results;
  Results.reserve(numGPUThreads(Config));
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    if (!Slice.Prepared || !isCanonicalResult(Slice.ResultKind, Slice.ResultBits))
      return invalidSlice(ThreadIndex);
    Results.push_back({Slice.Error,
                       ResultKind(Slice.ResultKind),
                       {Slice.ResultBits[0], Slice.ResultBits[1]}});
  }
  return Results;
}

bool poolRanOut(const Factory &Value) {
  auto Results = inspectThreadResults(Value);
  if (!Results)
    return false;
  bool RanOut = false;
  for (const ThreadResult &Result : Results.value()) {
    if (Result.ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_POOL)
      RanOut = true;
    else if (Result.ErrorCode)
      return false;
  }
  return RanOut;
}

namespace {

constexpr uint32_t MaxRunsPerGlobal = 1 << 16;
constexpr uint64_t MaxElements = uint64_t(1) << 26;

// Reads fixed-size records from the front of a layout.
class LayoutReader {
public:
  explicit LayoutReader(const std::vector<uint8_t> &Bytes) : Bytes(Bytes) {}

  template <class T> bool read(T &Value) {
    if (Bytes.size() - Offset < sizeof(T))
      return false;
    std::memcpy(&Value, Bytes.data() + Offset, sizeof(T));
    Offset += sizeof(T);
    return true;
  }
  // A name of Length bytes, then zeros up to a multiple of 8.
  bool readName(uint32_t Length, std::string &Name) {
    uint64_t Padded = (uint64_t(Length) + 7) & ~uint64_t(7);
    if (Bytes.size() - Offset < Padded)
      return false;
    Name.assign(reinterpret_cast<const char *>(Bytes.data() + Offset), Length);
    for (uint64_t I = Length; I < Padded; ++I)
      if (Bytes[Offset + I])
        return false;
    Offset += Padded;
    return Name.find('\0') == std::string::npos;
  }
  bool atEnd() const { return Offset == Bytes.size(); }

private:
  const std::vector<uint8_t> &Bytes;
  size_t Offset = 0;
};

// The element sizes each kind may have.
bool isValidElement(uint32_t Kind, uint32_t Size) {
  switch (Kind) {
  case INPUTGEN_GPU_VALUE_INTEGER:
    return Size == 1 || Size == 2 || Size == 4 || Size == 8;
  case INPUTGEN_GPU_VALUE_FLOAT:
    return Size == 4;
  case INPUTGEN_GPU_VALUE_DOUBLE:
    return Size == 8;
  case INPUTGEN_GPU_VALUE_POINTER:
    return Size == 4 || Size == 8;
  case INPUTGEN_GPU_VALUE_HALF:
    return Size == 2;
  case INPUTGEN_GPU_VALUE_INTEGER128:
    return Size == 16;
  default:
    return false;
  }
}

Error invalidLayout(const std::string &Why) {
  return Error("invalid input global layout: " + Why);
}

// Checks one run against its global, and marks the bytes it covers in Covered,
// which must not be covered yet.
Error checkRun(const InputGenGPUGlobalLayoutRun &Run, uint64_t GlobalBytes,
               std::vector<bool> &Covered, uint64_t &Elements) {
  if (!Run.Count || Run.Reserved || !isValidElement(Run.Kind, Run.Size))
    return invalidLayout("a run has no elements or an invalid kind or size");
  if (Run.RangeMin > Run.RangeMax ||
      (Run.Kind != INPUTGEN_GPU_VALUE_INTEGER &&
       (Run.RangeMin != INT64_MIN || Run.RangeMax != INT64_MAX)))
    return invalidLayout("a run has an invalid range");
  if (Run.Count > 1 && Run.Stride < Run.Size)
    return invalidLayout("a run's elements overlap");
  Elements += Run.Count;
  if (Elements > MaxElements)
    return invalidLayout("too many elements");
  // The last element ends within the global; no product overflows, since
  // Count is bounded and Stride is checked first.
  if (Run.Offset > GlobalBytes ||
      (Run.Count > 1 && Run.Stride > GlobalBytes / (Run.Count - 1)))
    return invalidLayout("a run lies outside its global");
  uint64_t Last = Run.Offset + Run.Stride * (Run.Count - 1);
  if (Last > GlobalBytes || Run.Size > GlobalBytes - Last)
    return invalidLayout("a run lies outside its global");
  for (uint64_t I = 0; I < Run.Count; ++I)
    for (uint64_t B = 0; B < Run.Size; ++B) {
      uint64_t At = Run.Offset + I * Run.Stride + B;
      if (Covered[At])
        return invalidLayout("runs overlap");
      Covered[At] = true;
    }
  return Error();
}

// The random word of the element at Offset of the global with NameHash. It
// depends on the launch's seed, not the thread's, so every thread reads the
// same value.
uint64_t globalRandom(uint64_t Seed, uint64_t NameHash, uint64_t Offset) {
  return inputgenGPUMix(inputgenGPUMix(Seed + 0x9e3779b97f4a7c15ULL) ^
                        inputgenGPUMix(NameHash ^ inputgenGPUMix(Offset)));
}

// Draws every element of Run into Bytes; pointer elements stay zero.
Error generateRun(const InputGenGPUGlobalLayoutRun &Run,
                  const FactoryConfig &Config, const InputGlobal &Global,
                  std::vector<uint8_t> &Bytes) {
  if (Run.Kind == INPUTGEN_GPU_VALUE_POINTER)
    return Error();
  InputGenGPUValueRanges Ranges = {Config.IntMin, Config.IntMax,
                                   Config.FloatMin, Config.FloatMax};
  // A !range is exact: values come from where it meets the integer range, and
  // from the !range alone when they do not meet.
  bool HasRange = Run.RangeMin != INT64_MIN || Run.RangeMax != INT64_MAX;
  int32_t Kind = int32_t(Run.Kind);
  if (HasRange)
    Kind |= INPUTGEN_GPU_VALUE_EXACT_HINT;
  for (uint64_t I = 0; I < Run.Count; ++I) {
    uint64_t Offset = Run.Offset + I * Run.Stride;
    uint64_t Bits[2] = {0, 0};
    if (!inputgenGPUDrawValue(
            &Ranges, globalRandom(Config.Seed, Global.NameHash, Offset), Offset,
            Run.Size, Kind, Run.RangeMin, Run.RangeMax, nullptr, 0, Bits))
      return Error("no value of the ranges fits the " +
                   std::to_string(Run.Size) + "-byte field at offset " +
                   std::to_string(Offset) + " of input global '" + Global.Name +
                   "'");
    for (uint32_t B = 0; B < Run.Size; ++B)
      Bytes[Offset + B] = uint8_t(Bits[B / 8] >> (B % 8 * 8));
  }
  return Error();
}

} // namespace

Result<std::vector<InputGlobal>>
generateInputGlobals(const std::vector<uint8_t> &Layout,
                     const FactoryConfig &Config) {
  LayoutReader Reader(Layout);
  InputGenGPUGlobalLayoutHeader Header;
  if (!Reader.read(Header) ||
      Header.Magic != INPUTGEN_GPU_GLOBAL_LAYOUT_MAGIC ||
      Header.Version != INPUTGEN_GPU_GLOBAL_LAYOUT_VERSION || Header.Reserved)
    return invalidLayout("bad header");
  std::vector<InputGlobal> Globals;
  std::set<std::string> Names;
  std::set<uint64_t> Hashes;
  uint64_t Elements = 0;
  for (uint32_t G = 0; G < Header.GlobalCount; ++G) {
    InputGenGPUGlobalLayoutEntry Entry;
    InputGlobal Global;
    if (!Reader.read(Entry) || !Entry.Size || Entry.Size > MaxGlobalBytes ||
        !Entry.NameBytes || Entry.NameBytes > MaxNameBytes ||
        Entry.RunCount > MaxRunsPerGlobal || Entry.Reserved ||
        (Entry.AddressSpace != 0 && Entry.AddressSpace != 1 &&
         Entry.AddressSpace != 4) ||
        !Reader.readName(Entry.NameBytes, Global.Name))
      return invalidLayout("bad global entry");
    Global.AddressSpace = Entry.AddressSpace;
    Global.NameHash =
        inputgenGPUNameHash(Global.Name.data(), Global.Name.size());
    if (!Names.insert(Global.Name).second ||
        !Hashes.insert(Global.NameHash).second)
      return invalidLayout("two globals share the name or name hash of '" +
                           Global.Name + "'");
    Global.Bytes.assign(Entry.Size, 0);
    std::vector<bool> Covered(Entry.Size);
    for (uint32_t R = 0; R < Entry.RunCount; ++R) {
      InputGenGPUGlobalLayoutRun Run;
      if (!Reader.read(Run))
        return invalidLayout("truncated");
      if (Error E = checkRun(Run, Entry.Size, Covered, Elements))
        return E;
      if (Error E = generateRun(Run, Config, Global, Global.Bytes))
        return E;
    }
    Globals.push_back(std::move(Global));
  }
  if (!Reader.atEnd())
    return invalidLayout("stray bytes after the last global");
  return Globals;
}

} // namespace inputgen_gpu
