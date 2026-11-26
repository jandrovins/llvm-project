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

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <new>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>
#include <type_traits>
#include <utility>

namespace inputgen_gpu {

FactoryBytes::FactoryBytes(size_t Size)
    : Data(static_cast<uint8_t *>(std::calloc(Size ? Size : 1, 1))),
      Size(Data ? Size : 0) {}

FactoryBytes::FactoryBytes(const FactoryBytes &Other) : FactoryBytes(Other.Size) {
  if (!Data)
    throw std::bad_alloc();
  std::memcpy(Data, Other.Data, Size);
}

// The error for a factory of Bytes the host could not allocate: calloc takes
// no memory for untouched pages, but the process needs the address space.
static Error hostAllocationError(uint64_t Bytes) {
  return Error("the host could not allocate its " + std::to_string(Bytes) +
               "-byte copy of the factory (the device's size; most of it is "
               "never touched, but it takes address space); lower "
               "--pool-bytes");
}

FactoryBytes::FactoryBytes(FactoryBytes &&Other) noexcept
    : Data(Other.Data), Size(Other.Size) {
  Other.Data = nullptr;
  Other.Size = 0;
}

FactoryBytes &FactoryBytes::operator=(FactoryBytes Other) noexcept {
  std::swap(Data, Other.Data);
  std::swap(Size, Other.Size);
  return *this;
}

FactoryBytes::~FactoryBytes() { std::free(Data); }

bool FactoryBytes::operator==(const FactoryBytes &Other) const {
  return Size == Other.Size && !std::memcmp(Data, Other.Data, Size);
}

static_assert(uint32_t(ResultKind::Integer) == INPUTGEN_GPU_VALUE_INTEGER &&
                  uint32_t(ResultKind::Float) == INPUTGEN_GPU_VALUE_FLOAT &&
                  uint32_t(ResultKind::Double) == INPUTGEN_GPU_VALUE_DOUBLE &&
                  uint32_t(ResultKind::Half) == INPUTGEN_GPU_VALUE_HALF &&
                  uint32_t(ResultKind::Integer128) ==
                      INPUTGEN_GPU_VALUE_INTEGER128,
              "result kinds are the device's value kinds");
static_assert(PoolErrorCode == INPUTGEN_GPU_FACTORY_ERROR_POOL &&
                  ObjectErrorCode == INPUTGEN_GPU_FACTORY_ERROR_OBJECT,
              "retryable error codes are the device's");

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

// Config with the pool sizes it means. An explicit pool, or 16 times
// ObjectBytes, but no more than an explicit largest pool; an explicit largest
// pool, or the larger of DefaultMaxPoolBytes and the pool. isValidGeometry
// rejects a default that overflows.
FactoryConfig withPoolBytes(FactoryConfig Config) {
  if (!Config.PoolBytes) {
    Config.PoolBytes = Config.ObjectBytes > INPUTGEN_GPU_MAX_POOL_BYTES / 16
                           ? UINT64_MAX
                           : 16 * Config.ObjectBytes;
    if (Config.MaxPoolBytes && Config.PoolBytes > Config.MaxPoolBytes)
      Config.PoolBytes = Config.MaxPoolBytes;
  }
  if (!Config.MaxPoolBytes)
    Config.MaxPoolBytes = Config.PoolBytes > DefaultMaxPoolBytes
                              ? Config.PoolBytes
                              : DefaultMaxPoolBytes;
  return Config;
}

// Geometry comes from the command line and from records. Object capacities and
// pools must be nonzero multiples of 16, so every object stays 16-byte
// aligned; object zero's reservation, ObjectBytes in a generation, must fit
// the pool, and the pool its largest size. The result slots, the table and the
// pool's three regions must fit the host.
bool isValidGeometry(const FactoryConfig &Config) {
  if (!numGPUThreads(Config) || !Config.ObjectBytes ||
      (Config.ObjectBytes & 15) ||
      Config.ObjectBytes > INPUTGEN_GPU_MAX_OBJECT_BYTES ||
      !Config.MaxObjects || Config.MaxObjects > INPUTGEN_GPU_MAX_OBJECTS ||
      !Config.PoolBytes || (Config.PoolBytes & 15) ||
      (Config.MaxPoolBytes & 15) || Config.PoolBytes > Config.MaxPoolBytes ||
      Config.MaxPoolBytes > INPUTGEN_GPU_MAX_POOL_BYTES)
    return false;
  // The result slots and the table may not take more than a pool may.
  uint64_t Pool = inputgenGPUPoolOffset(numGPUThreads(Config), Config.MaxObjects);
  return Pool <= INPUTGEN_GPU_MAX_POOL_BYTES &&
         Pool <= SIZE_MAX - 3 * Config.PoolBytes;
}

// The device generates multiples of 1/16, exact in a float within 2^20 of zero,
// so the range must lie there and hold one.
bool isValidFloatRange(const FactoryConfig &Config) {
  const double Limit = 1 << 20;
  return Config.FloatMin >= -Limit && Config.FloatMax <= Limit &&
         std::ceil(Config.FloatMin * 16) <= std::floor(Config.FloatMax * 16);
}

uint64_t poolOffset(const FactoryConfig &Config) {
  return inputgenGPUPoolOffset(numGPUThreads(Config), Config.MaxObjects);
}

uint64_t tableOffset(const FactoryConfig &Config) {
  return inputgenGPUTableOffset(numGPUThreads(Config));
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
  return inputgenGPUGlobalSectionOffset(numGPUThreads(Config),
                                        Config.MaxObjects, Config.PoolBytes);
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

// A factory with its header and launch state: ObjectCount objects and
// ArgumentBytes, UINT64_MAX for a generation, where the first thread sets it.
Result<Factory> makeFactory(const FactoryConfig &Config, uint32_t Mode,
                            std::vector<InputGlobal> Globals,
                            uint32_t ObjectCount, uint64_t ArgumentBytes) {
  Extents E = extents(Config);
  InputGenGPUFactoryHeader Header = {};
  Header.Version = INPUTGEN_GPU_FACTORY_VERSION;
  Header.Mode = Mode;
  std::memcpy(Header.NumTeams, E.Teams, sizeof(E.Teams));
  std::memcpy(Header.NumThreads, E.Threads, sizeof(E.Threads));
  Header.NumGPUThreads = numGPUThreads(Config);
  Header.MaxObjects = Config.MaxObjects;
  Header.ObjectBytes = Config.ObjectBytes;
  Header.ArgumentReservation = Mode == INPUTGEN_MODE_GENERATE
                                   ? Config.ObjectBytes
                                   : inputgenGPUArgumentReservation(ArgumentBytes);
  Header.PoolBytes = Config.PoolBytes;
  Header.MaxPoolBytes = Config.MaxPoolBytes;
  Header.Seed = Config.Seed;
  Header.IntMin = Config.IntMin;
  Header.IntMax = Config.IntMax;
  Header.FloatMin = Config.FloatMin;
  Header.FloatMax = Config.FloatMax;
  Header.GlobalCount = uint32_t(Globals.size());
  Header.GlobalMismatch = Globals.empty() ? 0 : INPUTGEN_GPU_GLOBALS_UNCHECKED;
  InputGenGPULaunchState Launch = {};
  Launch.ObjectCount = ObjectCount;
  Launch.ArgumentBytes = ArgumentBytes;
  Launch.PoolTop = Header.ArgumentReservation;
  uint64_t Section = globalSectionOffset(Config);
  uint64_t SectionBytes = globalSectionBytes(Globals);
  Factory Value;
  Value.Config = Config;
  Value.Mode = Mode;
  Value.ArgumentReservation = Header.ArgumentReservation;
  Value.Globals = std::move(Globals);
  Value.Bytes = FactoryBytes(Section + SectionBytes);
  if (!Value.data())
    return hostAllocationError(Section + SectionBytes);
  std::memcpy(Value.data(), &Header, sizeof(Header));
  std::memcpy(Value.data() + inputgenGPULaunchStateOffset(), &Launch,
              sizeof(Launch));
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

Error validateGenerationConfig(const FactoryConfig &Given) {
  FactoryConfig Config = withPoolBytes(Given);
  if (!isValidGeometry(Config))
    return Error("invalid InputGen factory layout");
  if (Config.ObjectBytes > Config.PoolBytes)
    return Error("the pool of " + std::to_string(Config.PoolBytes) +
                 " bytes cannot hold the arguments' object of " +
                 std::to_string(Config.ObjectBytes) + " bytes");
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
                     std::move(Globals), 1, UINT64_MAX);
}

namespace {

// Offsets on the host come from Factory::Config and the reservation the host
// set, never from the header or the launch state in a factory's bytes, which
// come back from the device, where user code shares that memory.
const InputGenGPUResultSlot &slotAt(const Factory &Value,
                                    uint32_t ThreadIndex) {
  return *reinterpret_cast<const InputGenGPUResultSlot *>(
      Value.data() + inputgenGPUResultOffset(ThreadIndex));
}

InputGenGPULaunchState launchStateOf(const Factory &Value) {
  InputGenGPULaunchState Launch;
  std::memcpy(&Launch, Value.data() + inputgenGPULaunchStateOffset(),
              sizeof(Launch));
  return Launch;
}

const InputGenGPUFactoryPointerRelation *tableOf(const Factory &Value) {
  return reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(
      Value.data() + tableOffset(Value.Config));
}

const InputGenGPUObjectPieces *pieceRows(const Factory &Value) {
  return reinterpret_cast<const InputGenGPUObjectPieces *>(
      Value.data() + inputgenGPUPieceTableOffset(numGPUThreads(Value.Config),
                                                 Value.Config.MaxObjects));
}

using Piece = ObjectPiece;
using Pieces = std::vector<Piece>;

// The bytes an object holds: the end of its last piece.
uint64_t capacityOf(const Pieces &Object) {
  return Object.empty() ? 0 : Object.back().Start + Object.back().Bytes;
}

// The byte at Offset of an object in the pool region Region (0 data, 1 mask,
// 2 saved input); Offset is below the object's capacity.
const uint8_t *byteAt(const Factory &Value, const Pieces &Object,
                      uint64_t Offset, unsigned Region) {
  for (const Piece &P : Object)
    if (Offset - P.Start < P.Bytes)
      return Value.data() + poolOffset(Value.Config) +
             Region * Value.Config.PoolBytes + P.PoolAt + (Offset - P.Start);
  return nullptr;
}

// A replay's objects: object zero's ArgumentBytes at the start of the pool,
// then each other object in one piece of its capacity, packed in id order
// after Reservation.
std::vector<Pieces> packedObjects(uint64_t Reservation, uint64_t ArgumentBytes,
                                  const std::vector<uint64_t> &Capacities) {
  std::vector<Pieces> Objects(Capacities.size());
  Objects[0].push_back({0, 0, ArgumentBytes});
  uint64_t At = Reservation;
  for (size_t K = 1; K < Capacities.size(); ++K) {
    Objects[K].push_back({0, At, Capacities[K]});
    At += Capacities[K];
  }
  return Objects;
}

// Where the bytes of each object of a launch of ObjectCount objects are, and
// whether the host may trust it. Object zero holds the ArgumentBytes at the
// start of the pool. A replay's other objects are where the host put them,
// one piece each, from Capacities. A generation's come from the piece table
// the device filled, in memory user code shares, so every row is checked: a
// first capacity of 16 to the largest object, pieces that double from it but
// for a clipped last one, taken in order with none skipped, all inside
// [ArgumentReservation, PoolTop), with PoolTop inside the pool, and no two
// overlapping.
Result<std::vector<Pieces>> objectPieces(const Factory &Value,
                                         uint32_t ObjectCount,
                                         uint64_t ArgumentBytes) {
  const Error Invalid("the launch's piece table is invalid");
  if (!ObjectCount || ObjectCount > Value.Config.MaxObjects ||
      ArgumentBytes > Value.ArgumentReservation)
    return Invalid;
  if (Value.Mode == INPUTGEN_MODE_REPLAY) {
    if (Value.Capacities.size() != ObjectCount)
      return Invalid;
    return packedObjects(Value.ArgumentReservation, ArgumentBytes,
                         Value.Capacities);
  }
  std::vector<Pieces> Objects(ObjectCount);
  Objects[0].push_back({0, 0, ArgumentBytes});
  uint64_t Top = launchStateOf(Value).PoolTop;
  if (Top % 16 || Top < Value.ArgumentReservation ||
      Top > Value.Config.PoolBytes)
    return Invalid;
  std::vector<std::pair<uint64_t, uint64_t>> Taken;
  const InputGenGPUObjectPieces *Rows = pieceRows(Value);
  for (uint32_t K = 1; K < ObjectCount; ++K) {
    const InputGenGPUObjectPieces &Row = Rows[K - 1];
    uint64_t First = uint64_t(Row.First) * 16, End = uint64_t(Row.End) * 16;
    if (!First || First > INPUTGEN_GPU_MAX_OBJECT_BYTES || End < First ||
        End > INPUTGEN_GPU_MAX_OBJECT_BYTES)
      return Invalid;
    for (uint32_t J = 0; J < INPUTGEN_GPU_MAX_PIECES; ++J) {
      uint64_t Start = J ? First << (J - 1) : 0;
      uint64_t Base = uint64_t(Row.Bases[J]) * 16;
      if (Start >= End) {
        if (Base)
          return Invalid;
        continue;
      }
      uint64_t Bytes = std::min(J ? Start : First, End - Start);
      if (Base < Value.ArgumentReservation || Base > Top ||
          Bytes > Top - Base)
        return Invalid;
      Objects[K].push_back({Start, Base, Bytes});
      Taken.push_back({Base, Base + Bytes});
    }
    if (capacityOf(Objects[K]) != End)
      return Invalid;
  }
  std::sort(Taken.begin(), Taken.end());
  for (size_t I = 1; I < Taken.size(); ++I)
    if (Taken[I].first < Taken[I - 1].second)
      return Invalid;
  return Objects;
}

// Whether the relations of a table of ObjectCount objects, from a file or
// from memory user code shares, name objects of the launch and fields and
// targets inside them.
bool hasValidRelations(const InputGenGPUFactoryPointerRelation *Relations,
                       uint32_t ObjectCount,
                       const std::vector<Pieces> &Objects) {
  for (uint32_t I = 0; I + 1 < ObjectCount; ++I) {
    const InputGenGPUFactoryPointerRelation &Relation = Relations[I];
    // Only object zero holds a by-value argument's pointer.
    if (Relation.OwnerObject >= ObjectCount ||
        Relation.TargetObject >= ObjectCount ||
        (Relation.ValueKind != INPUTGEN_GPU_VALUE_POINTER &&
         Relation.ValueKind != INPUTGEN_GPU_VALUE_GLOBAL_POINTER &&
         !(Relation.ValueKind == INPUTGEN_GPU_VALUE_BYVAL_POINTER &&
           Relation.OwnerObject == 0)))
      return false;
    uint64_t OwnerCapacity = capacityOf(Objects[Relation.OwnerObject]);
    if (Relation.FieldOffset > OwnerCapacity ||
        sizeof(uint64_t) > OwnerCapacity - Relation.FieldOffset ||
        Relation.TargetOffset > capacityOf(Objects[Relation.TargetObject]))
      return false;
  }
  return true;
}

// The capacity a record gives each object of a launch (see
// InputGenGPUInputFileHeader): object zero the reservation of its arguments; a replay's other
// objects what their record gave them; a generation's by-value object the
// whole object made for its struct, and any other object the end of its last
// decided byte, of any state, rounded up to 16 and at least 16.
std::vector<uint64_t>
recordedCapacities(const Factory &Value, const std::vector<Pieces> &Objects) {
  if (Value.Mode == INPUTGEN_MODE_REPLAY)
    return Value.Capacities;
  std::vector<uint64_t> Capacities(Objects.size());
  Capacities[0] =
      inputgenGPUArgumentReservation(launchStateOf(Value).ArgumentBytes);
  std::vector<bool> ByValue(Objects.size());
  const InputGenGPUFactoryPointerRelation *Relations = tableOf(Value);
  for (size_t I = 0; I + 1 < Objects.size(); ++I)
    if (Relations[I].ValueKind == INPUTGEN_GPU_VALUE_BYVAL_POINTER)
      ByValue[Relations[I].TargetObject] = true;
  const uint8_t *Masks =
      Value.data() + poolOffset(Value.Config) + Value.Config.PoolBytes;
  for (size_t K = 1; K < Objects.size(); ++K) {
    if (ByValue[K]) {
      Capacities[K] = capacityOf(Objects[K]);
      continue;
    }
    uint64_t End = 0;
    for (const Piece &P : Objects[K])
      for (uint64_t I = 0; I < P.Bytes; ++I)
        if (Masks[P.PoolAt + I] != INPUTGEN_GPU_BYTE_UNSEEN)
          End = std::max(End, P.Start + I + 1);
    Capacities[K] = std::max<uint64_t>(16, align16(End));
  }
  return Capacities;
}

// The objects of Value's launch, as the host may trust them: its piece table
// and relations checked against its configuration.
Result<std::vector<Pieces>> trustedObjects(const Factory &Value) {
  InputGenGPULaunchState Launch = launchStateOf(Value);
  auto Objects = objectPieces(Value, Launch.ObjectCount, Launch.ArgumentBytes);
  if (!Objects)
    return Objects.error();
  if (!hasValidRelations(tableOf(Value), Launch.ObjectCount, Objects.value()))
    return Error("the launch's object table is invalid");
  return Objects;
}

// Whether a mask byte may be in a record.
bool isRecordedMask(uint8_t Mask) {
  return Mask == INPUTGEN_GPU_BYTE_UNSEEN || Mask == INPUTGEN_GPU_BYTE_INPUT ||
         Mask == INPUTGEN_GPU_BYTE_WRITTEN;
}

// Whether a device result is in the result slot's canonical form for its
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

Error launchFailure(const LaunchError &Failure) {
  return Error("device GPU thread " + std::to_string(Failure.Thread) +
               " reported InputGen factory error " +
               std::to_string(Failure.Code));
}

} // namespace

Result<uint64_t> byValSlotBytes(const std::vector<uint8_t> &Table) {
  if (Table.size() % sizeof(InputGenGPUByValSlot))
    return Error("invalid by-value slot table: its size is not a whole number "
                 "of entries");
  uint64_t Bytes = 0;
  for (size_t At = 0; At < Table.size(); At += sizeof(InputGenGPUByValSlot)) {
    InputGenGPUByValSlot Slot;
    std::memcpy(&Slot, Table.data() + At, sizeof(Slot));
    if (Slot.SlotOffset % 16 || Slot.Size > INPUTGEN_GPU_MAX_OBJECT_BYTES ||
        Slot.SlotOffset > INPUTGEN_GPU_MAX_POOL_BYTES)
      return Error("invalid by-value slot table: a slot is misplaced or too "
                   "large");
    Bytes = std::max(Bytes, Slot.SlotOffset + align16(Slot.Size));
  }
  return Bytes;
}

namespace {

// The parts of a factory the host may have written before a launch: the
// header through the tables, each region of the pool up to PoolTop (object
// zero's reservation in a generation, the recorded objects in a replay), and
// the input globals. The launch state's PoolTop is the host's own before a
// launch; after one, the caller checks it.
std::vector<FactoryRange> writtenRanges(const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  uint64_t Pool = poolOffset(Config);
  std::vector<FactoryRange> Ranges = {{0, Pool}};
  uint64_t Top = std::min(launchStateOf(Value).PoolTop, Config.PoolBytes);
  for (unsigned Region = 0; Region < 3; ++Region)
    Ranges.push_back({Pool + Region * Config.PoolBytes, Top});
  uint64_t Section = globalSectionOffset(Config);
  Ranges.push_back({Section, globalSectionBytes(Value.Globals)});
  return Ranges;
}

} // namespace

std::vector<FactoryRange> uploadRanges(const Factory &Value) {
  return writtenRanges(Value);
}

std::vector<FactoryRange> globalSetupRanges(const Factory &Value) {
  return {{0, sizeof(InputGenGPUFactoryHeader)},
          {globalSectionOffset(Value.Config), globalTableBytes(Value.Globals)}};
}

FactoryRange fixedRange(const Factory &Value) {
  return {0, poolOffset(Value.Config)};
}

std::vector<FactoryRange> usedPoolRanges(const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  uint64_t Top = Value.Mode == INPUTGEN_MODE_REPLAY
                     ? Config.PoolBytes
                     : launchStateOf(Value).PoolTop;
  if (Top % 16 || Top > Config.PoolBytes)
    return {};
  uint64_t Pool = poolOffset(Config);
  std::vector<FactoryRange> Ranges;
  for (unsigned Region = 0; Region < 3; ++Region)
    Ranges.push_back({Pool + Region * Config.PoolBytes, Top});
  return Ranges;
}

uint64_t defaultPoolBytes(const FactoryConfig &Config,
                          const std::vector<InputGlobal> &Globals,
                          uint64_t SlotBytes, uint64_t DeviceBytes) {
  uint64_t Budget = std::min(MaxDefaultFactoryBytes, DeviceBytes / 2);
  uint32_t Threads = numGPUThreads(Config);
  if (!Threads || !Config.MaxObjects ||
      Config.MaxObjects > INPUTGEN_GPU_MAX_OBJECTS || SlotBytes % 16 ||
      SlotBytes > INPUTGEN_GPU_MAX_POOL_BYTES / 2 / Threads)
    return 0;
  uint64_t Fixed = inputgenGPUPoolOffset(Threads, Config.MaxObjects);
  uint64_t Others = Fixed + globalSectionBytes(Globals) + 16 +
                    2 * uint64_t(Threads) * SlotBytes;
  if (Others >= Budget)
    return 0;
  uint64_t Pool = (Budget - Others) / 3 & ~uint64_t(15);
  return std::min(Pool, INPUTGEN_GPU_MAX_POOL_BYTES);
}

Error addByValSlots(Factory &Value, uint64_t SlotBytes) {
  if (!SlotBytes)
    return Error();
  uint64_t Threads = numGPUThreads(Value.Config);
  if (SlotBytes % 16 || SlotBytes > INPUTGEN_GPU_MAX_POOL_BYTES / 2 / Threads)
    return Error("the by-value slots of " + std::to_string(Threads) +
                 " threads of " + std::to_string(SlotBytes) +
                 " bytes each are too large");
  InputGenGPULaunchState Launch = launchStateOf(Value);
  if (Launch.ByValSlotBytes)
    return Error("the factory already has by-value slots");
  Launch.ByValSlotOffset = align16(Value.size());
  Launch.ByValSlotBytes = SlotBytes;
  // Only the parts written so far are copied, so that the pool's untouched
  // bytes stay untouched.
  FactoryBytes Grown(Launch.ByValSlotOffset + 2 * Threads * SlotBytes);
  if (!Grown.data())
    return hostAllocationError(Launch.ByValSlotOffset + 2 * Threads * SlotBytes);
  for (const FactoryRange &Range : writtenRanges(Value))
    std::memcpy(Grown.data() + Range.Offset, Value.data() + Range.Offset,
                Range.Bytes);
  Value.Bytes = std::move(Grown);
  std::memcpy(Value.data() + inputgenGPULaunchStateOffset(), &Launch,
              sizeof(Launch));
  return Error();
}

Result<Factory> createReplayFactory(const std::string &Filename,
                                    uint64_t MaxPoolBytes) {
  if (!MaxPoolBytes)
    MaxPoolBytes = DefaultMaxPoolBytes;
  std::ifstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open replay data file '" + Filename + "'");
  // This form reports a read error in the stream state rather than throwing.
  std::ostringstream Contents;
  Contents << File.rdbuf();
  if (!Contents)
    return Error("failed to read InputGen data");
  const std::string Buffer = Contents.str();
  const auto *Bytes = reinterpret_cast<const uint8_t *>(Buffer.data());

  const Error Invalid("invalid InputGen data file '" + Filename + "'");
  InputGenGPUInputFileHeader Header;
  if (Buffer.size() < sizeof(Header))
    return Invalid;
  std::memcpy(&Header, Buffer.data(), sizeof(Header));
  if (Header.Magic != INPUTGEN_GPU_INPUT_MAGIC ||
      Header.Version != INPUTGEN_GPU_FACTORY_VERSION || Header.Reserved ||
      Header.Unused || Header.GlobalCount > MaxGlobals || !Header.ObjectCount ||
      Header.ObjectCount > INPUTGEN_GPU_MAX_OBJECTS ||
      Header.ArgumentBytes > INPUTGEN_GPU_MAX_OBJECT_BYTES)
    return Invalid;
  FactoryConfig Config;
  Config.NumTeamsX = Header.NumTeams[0];
  Config.NumTeamsY = Header.NumTeams[1];
  Config.NumTeamsZ = Header.NumTeams[2];
  Config.NumThreadsX = Header.NumThreads[0];
  Config.NumThreadsY = Header.NumThreads[1];
  Config.NumThreadsZ = Header.NumThreads[2];
  // A replay adds no object, so it has no first capacity to give one; the
  // arguments' reservation stands in for it, as the most argument bytes.
  uint64_t Reservation = inputgenGPUArgumentReservation(Header.ArgumentBytes);
  Config.ObjectBytes = Reservation;
  Config.MaxObjects = Header.ObjectCount;
  Config.Seed = Header.Seed;
  Config.IntMin = Header.IntMin;
  Config.IntMax = Header.IntMax;
  Config.FloatMin = Header.FloatMin;
  Config.FloatMax = Header.FloatMax;

  // The table's rows, then each object's capacity, extent and recorded bytes:
  // check every count against the file before anything is allocated.
  size_t At = sizeof(Header);
  uint64_t RowBytes = uint64_t(Header.ObjectCount - 1) *
                      sizeof(InputGenGPUFactoryPointerRelation);
  if (Buffer.size() - At < RowBytes)
    return Invalid;
  std::vector<InputGenGPUFactoryPointerRelation> Rows(Header.ObjectCount - 1);
  std::memcpy(Rows.data(), Buffer.data() + At, RowBytes);
  At += RowBytes;
  for (const InputGenGPUFactoryPointerRelation &Row : Rows)
    if (Row.Live || Row.Key || Row.Reserved)
      return Invalid;
  struct Recorded {
    size_t At;
    uint64_t Bytes;
  };
  std::vector<Recorded> Objects;
  std::vector<uint64_t> Capacities;
  // Replay never adds an object, so the pool is what the recorded ones take,
  // object zero's reservation and every other capacity, which must not pass
  // the replay's bound: a few bytes of a corrupt record must not make the host
  // allocate more than it was allowed to.
  uint64_t Pool = Reservation;
  for (uint32_t I = 0; I < Header.ObjectCount; ++I) {
    uint64_t Sizes[2];
    if ((Buffer.size() - At) / sizeof(uint64_t) < 2)
      return Invalid;
    std::memcpy(Sizes, Buffer.data() + At, sizeof(Sizes));
    At += sizeof(Sizes);
    uint64_t Capacity = Sizes[0], Extent = Sizes[1];
    // Object zero holds the arguments in its reservation; any other object
    // has a capacity a token's offset reaches, whatever the pool may hold.
    if (I ? !Capacity || Capacity % 16 ||
                Capacity > INPUTGEN_GPU_MAX_OBJECT_BYTES
          : Capacity != Reservation)
      return Invalid;
    if (Extent % 16 || Extent > Capacity || (Buffer.size() - At) / 2 < Extent)
      return Invalid;
    if (I) {
      if (Capacity > INPUTGEN_GPU_MAX_POOL_BYTES - Pool)
        return Invalid;
      Pool += Capacity;
    }
    // Only argument bytes can be input in object zero.
    uint64_t Limit = I ? Capacity : Header.ArgumentBytes;
    const uint8_t *Data = Bytes + At;
    const uint8_t *Mask = Data + Extent;
    bool LastBlockUsed = !Extent;
    for (uint64_t Offset = 0; Offset < Extent; ++Offset) {
      // A byte stored to before anything read it starts at 0, in the run and
      // in its record.
      bool Input = Mask[Offset] != INPUTGEN_GPU_BYTE_UNSEEN;
      bool Zero = !Input || Mask[Offset] == INPUTGEN_GPU_BYTE_WRITTEN;
      if (!isRecordedMask(Mask[Offset]) || (Zero && Data[Offset]) ||
          (Input && Offset >= Limit))
        return Invalid;
      LastBlockUsed |= Input && Offset >= Extent - 16;
    }
    // The writer records each object up to its last input byte, so a record
    // that ends an object on an empty block is not one it wrote.
    if (!LastBlockUsed)
      return Invalid;
    Objects.push_back({At, Extent});
    Capacities.push_back(Capacity);
    At += 2 * Extent;
  }
  if (Pool > MaxPoolBytes)
    return Error("invalid InputGen data file '" + Filename +
                 "': its objects need a pool of " + std::to_string(Pool) +
                 " bytes, more than the largest pool, " +
                 std::to_string(MaxPoolBytes) + " bytes; raise --max-pool-bytes");
  Config.PoolBytes = Config.MaxPoolBytes = Pool;
  if (!isValidGeometry(Config) || Config.IntMin > Config.IntMax ||
      !isValidFloatRange(Config))
    return Invalid;
  // The result slots and the tables grow with the recorded geometry, for which
  // the record holds no bytes, so a few bytes of it could ask for gigabytes:
  // they may take no more than the larger of the largest pool and its default.
  uint64_t Slots =
      inputgenGPUPoolOffset(numGPUThreads(Config), Config.MaxObjects);
  uint64_t SlotLimit = std::max(MaxPoolBytes, DefaultMaxPoolBytes);
  if (Slots > SlotLimit)
    return Error("invalid InputGen data file '" + Filename +
                 "': its launch needs " + std::to_string(Slots) +
                 " bytes of result slots and object tables, more than " +
                 std::to_string(SlotLimit) + " bytes; raise --max-pool-bytes");
  std::vector<Pieces> Placed =
      packedObjects(Reservation, Header.ArgumentBytes, Capacities);
  if (!hasValidRelations(Rows.data(), Header.ObjectCount, Placed))
    return Invalid;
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
  auto Made = makeFactory(Config, INPUTGEN_MODE_REPLAY, std::move(Globals),
                          Header.ObjectCount, Header.ArgumentBytes);
  if (!Made)
    return Made.error();
  Factory Value = std::move(Made).value();
  Value.Capacities = std::move(Capacities);
  std::memcpy(Value.data() + tableOffset(Config), Rows.data(), RowBytes);
  // Each object in its one piece, which the piece table names for the device.
  auto *PieceRows = reinterpret_cast<InputGenGPUObjectPieces *>(
      Value.data() + inputgenGPUPieceTableOffset(numGPUThreads(Config),
                                                 Config.MaxObjects));
  for (uint32_t I = 0; I < Header.ObjectCount; ++I) {
    const Piece &P = Placed[I][0];
    if (I) {
      PieceRows[I - 1].First = PieceRows[I - 1].End = uint32_t(P.Bytes / 16);
      PieceRows[I - 1].Bases[0] = uint32_t(P.PoolAt / 16);
    }
    uint8_t *Data = Value.data() + poolOffset(Config) + P.PoolAt;
    std::memcpy(Data, Bytes + Objects[I].At, Objects[I].Bytes);
    std::memcpy(Data + Config.PoolBytes, Bytes + Objects[I].At + Objects[I].Bytes,
                Objects[I].Bytes);
  }
  InputGenGPULaunchState Launch = launchStateOf(Value);
  Launch.PoolTop = Pool;
  std::memcpy(Value.data() + inputgenGPULaunchStateOffset(), &Launch,
              sizeof(Launch));
  return Value;
}

Error checkNativeReplay(const Factory &Value) {
  InputGenGPULaunchState Launch = launchStateOf(Value);
  const InputGenGPUFactoryPointerRelation *Relations = tableOf(Value);
  auto Objects = trustedObjects(Value);
  if (!Objects)
    return invalidSlice(0);
  for (uint32_t I = 0; I + 1 < Launch.ObjectCount; ++I) {
    const InputGenGPUFactoryPointerRelation &Field = Relations[I];
    bool Usable = true;
    for (uint64_t Byte = 0; Byte < sizeof(uint64_t); ++Byte)
      Usable &= *byteAt(Value, Objects.value()[Field.OwnerObject],
                        Field.FieldOffset + Byte, 1) == INPUTGEN_GPU_BYTE_UNSEEN;
    for (uint32_t J = 0; J < I; ++J)
      Usable &=
          Relations[J].OwnerObject != Field.OwnerObject ||
          Relations[J].FieldOffset + sizeof(uint64_t) <= Field.FieldOffset ||
          Field.FieldOffset + sizeof(uint64_t) <= Relations[J].FieldOffset;
    if (!Usable)
      return Error("the record has a pointer field that is also scalar input "
                   "or overlaps another, which only checked replay accepts");
  }
  return Error();
}

LaunchError inspectLaunchError(const Factory &Value) {
  uint64_t Word = launchStateOf(Value).ErrorWord;
  return {uint32_t(Word), uint32_t(Word >> 32)};
}

uint64_t neededObjectBytes(const Factory &Value) {
  return launchStateOf(Value).NeededObjectBytes;
}

std::optional<FactoryConfig>
retryConfig(const FactoryConfig &Ran, uint32_t Code, uint32_t ObjectCount,
            uint64_t ArgumentBytes, uint64_t NeededBytes, uint32_t PoolFailure,
            MemoryNeeds &Needs) {
  if (Code != PoolErrorCode && Code != ObjectErrorCode)
    return std::nullopt;
  uint64_t Max = Ran.MaxPoolBytes;
  // A pool smaller than the largest is the one the user asked for, and a pool
  // that ran out for no known reason was not one the runtime reported.
  if (Code == PoolErrorCode &&
      (Ran.PoolBytes < Max ||
       (PoolFailure != PoolCreation && PoolFailure != PoolGrowth)))
    return std::nullopt;
  // Objects shrink only when a new one did not fit and none grew; any other
  // rerun gives every object a first piece that holds what any needed.
  bool Shrink =
      Code == PoolErrorCode && PoolFailure == PoolCreation && !NeededBytes;
  uint64_t Limit =
      std::min<uint64_t>(Max, INPUTGEN_GPU_MAX_OBJECT_BYTES) & ~uint64_t(15);
  // The device makes error 3 of an access no object up to Limit holds, and a
  // generation starts ArgumentBytes at UINT64_MAX until a thread sets it.
  if (ArgumentBytes == UINT64_MAX)
    ArgumentBytes = 0;
  if (ArgumentBytes > Limit || NeededBytes > Limit)
    return std::nullopt;
  uint64_t Least = std::max(ArgumentBytes, NeededBytes);
  Needs.ObjectBytes = std::max(Needs.ObjectBytes, (Least + 15) & ~uint64_t(15));
  // After a new object did not fit, it is one more.
  uint64_t Count = std::min<uint64_t>(ObjectCount, Ran.MaxObjects) +
                   (Code == PoolErrorCode && PoolFailure == PoolCreation);
  Needs.Objects = uint32_t(std::max<uint64_t>(Needs.Objects, Count));

  FactoryConfig Next = Ran;
  Next.PoolBytes = Max;
  uint64_t Slots = std::max<uint64_t>(16, 2 * uint64_t(Needs.Objects));
  uint64_t Objects =
      std::max(std::min(Limit, Max / Slots) & ~uint64_t(15), Needs.ObjectBytes);
  if (!Objects || Objects > Limit || Max / Objects < Needs.Objects ||
      (Shrink ? Objects >= Ran.ObjectBytes : Objects <= Ran.ObjectBytes))
    return std::nullopt;
  Next.ObjectBytes = Objects;
  return Next;
}

std::optional<FactoryConfig> retryConfig(const Factory &Ran,
                                         MemoryNeeds &Needs) {
  InputGenGPULaunchState Launch = launchStateOf(Ran);
  return retryConfig(Ran.Config, uint32_t(Launch.ErrorWord), Launch.ObjectCount,
                     Launch.ArgumentBytes, Launch.NeededObjectBytes,
                     Launch.PoolFailure, Needs);
}

Result<ObjectLayout> describeObjects(const Factory &Value) {
  InputGenGPULaunchState Launch = launchStateOf(Value);
  const InputGenGPUFactoryPointerRelation *Relations = tableOf(Value);
  auto Objects = trustedObjects(Value);
  if (!Objects)
    return Objects.error();
  ObjectLayout Layout;
  Layout.ObjectCount = Launch.ObjectCount;
  Layout.ArgumentBytes = Launch.ArgumentBytes;
  for (uint32_t I = 0; I + 1 < Launch.ObjectCount; ++I)
    Layout.Relations.push_back(
        {Relations[I].OwnerObject, Relations[I].FieldOffset,
         Relations[I].TargetObject, Relations[I].TargetOffset,
         Relations[I].ValueKind});
  Layout.Spans = recordedCapacities(Value, Objects.value());
  Layout.Spans[0] = Launch.ArgumentBytes;
  Layout.Pieces = std::move(Objects.value());
  return Layout;
}

Error checkNativeByValues(const ObjectLayout &Layout,
                          const std::vector<uint8_t> &Table, uint32_t Count) {
  if (Table.size() != uint64_t(Count) * sizeof(InputGenGPUByValSlot))
    return Error("the replay image's by-value table does not hold its " +
                 std::to_string(Count) + " entries");
  std::vector<bool> Taken(Layout.Relations.size());
  for (uint32_t I = 0; I < Count; ++I) {
    InputGenGPUByValSlot Slot;
    std::memcpy(&Slot, Table.data() + I * sizeof(Slot), sizeof(Slot));
    size_t Found = Layout.Relations.size();
    for (size_t R = 0; R < Layout.Relations.size(); ++R)
      if (Layout.Relations[R].Owner == 0 &&
          Layout.Relations[R].FieldOffset == Slot.ArgumentOffset)
        Found = R;
    if (Found == Layout.Relations.size())
      return Error("the record has no object for the by-value argument at "
                   "offset " +
                   std::to_string(Slot.ArgumentOffset) +
                   " of the replay image's arguments");
    const ObjectRelation &Relation = Layout.Relations[Found];
    if (Relation.Kind != INPUTGEN_GPU_VALUE_BYVAL_POINTER ||
        Relation.TargetOffset || Layout.Spans[Relation.Target] < Slot.Size)
      return Error("the record's object for the by-value argument at offset " +
                   std::to_string(Slot.ArgumentOffset) +
                   " of the arguments is not one of its " +
                   std::to_string(Slot.Size) + "-byte struct");
    Taken[Found] = true;
  }
  for (size_t R = 0; R < Layout.Relations.size(); ++R)
    if (Layout.Relations[R].Kind == INPUTGEN_GPU_VALUE_BYVAL_POINTER &&
        !Taken[R])
      return Error("the record has a by-value argument at offset " +
                   std::to_string(Layout.Relations[R].FieldOffset) +
                   " that the replay image does not take");
  return Error();
}

std::vector<ObjectDigest> objectDigests(const Factory &Value,
                                        const ObjectLayout &Layout) {
  // Breadth-first from the arguments, each object's fields by offset; the
  // first path that reaches an object names it.
  std::vector<std::string> Paths(Layout.ObjectCount);
  std::vector<uint32_t> Order;
  std::vector<bool> Seen(Layout.ObjectCount);
  Paths[0] = "args";
  Seen[0] = true;
  Order.push_back(0);
  for (size_t Next = 0; Next < Order.size(); ++Next) {
    std::vector<ObjectRelation> Fields;
    for (const ObjectRelation &R : Layout.Relations)
      if (R.Owner == Order[Next])
        Fields.push_back(R);
    std::sort(Fields.begin(), Fields.end(),
              [](const ObjectRelation &A, const ObjectRelation &B) {
                return A.FieldOffset < B.FieldOffset;
              });
    for (const ObjectRelation &R : Fields) {
      if (Seen[R.Target])
        continue;
      Seen[R.Target] = true;
      Paths[R.Target] =
          Paths[Order[Next]] + "+" + std::to_string(R.FieldOffset);
      Order.push_back(R.Target);
    }
  }
  for (uint32_t I = 0; I < Layout.ObjectCount; ++I)
    if (!Seen[I]) {
      Paths[I] = "#" + std::to_string(I);
      Order.push_back(I);
    }
  std::vector<ObjectDigest> Digests;
  for (uint32_t Object : Order) {
    const Pieces &Parts = Layout.Pieces[Object];
    uint64_t Capacity = Layout.Spans[Object];
    std::vector<bool> Skip(Capacity);
    for (const ObjectRelation &R : Layout.Relations)
      if (R.Owner == Object)
        for (uint64_t I = 0; I < sizeof(uint64_t); ++I)
          Skip[R.FieldOffset + I] = true;
    uint64_t Hash = 0xcbf29ce484222325ULL;
    for (const Piece &P : Parts) {
      const uint8_t *Data = Value.data() + poolOffset(Value.Config) + P.PoolAt;
      for (uint64_t I = 0; I < P.Bytes && P.Start + I < Capacity; ++I)
        if (!Skip[P.Start + I]) {
          Hash ^= Data[I];
          Hash *= 0x100000001b3ULL;
        }
    }
    Digests.push_back({Paths[Object], Hash});
  }
  return Digests;
}

Error writeGenerationRecord(const std::string &Filename, const Factory &Value) {
  const FactoryConfig &Config = Value.Config;

  // These fields are in memory user code shares. A reported error wins.
  LaunchError Failure = inspectLaunchError(Value);
  if (Failure.Code)
    return launchFailure(Failure);
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex)
    if (!slotAt(Value, ThreadIndex).Prepared)
      return invalidSlice(ThreadIndex);
  InputGenGPULaunchState Launch = launchStateOf(Value);
  const InputGenGPUFactoryPointerRelation *Relations = tableOf(Value);
  // Never write a record that replay would reject.
  auto Placed = trustedObjects(Value);
  if (!Placed)
    return Error("generated an invalid InputGen record");

  // A record is the table's rows, with the runtime's words zero, then each
  // object up to its last input or written-first byte: each such byte's saved
  // value and its mask, every other byte zero.
  std::vector<InputGenGPUFactoryPointerRelation> Rows(
      Relations, Relations + Launch.ObjectCount - 1);
  for (InputGenGPUFactoryPointerRelation &Row : Rows)
    Row.Live = Row.Key = Row.Reserved = 0;
  std::vector<uint8_t> Objects;
  std::vector<uint64_t> Capacities =
      recordedCapacities(Value, Placed.value());
  const uint8_t *Pool = Value.data() + poolOffset(Config);
  auto Recorded = [](uint8_t Mask) {
    return Mask == INPUTGEN_GPU_BYTE_INPUT || Mask == INPUTGEN_GPU_BYTE_WRITTEN;
  };
  for (uint32_t ObjectIndex = 0; ObjectIndex < Launch.ObjectCount;
       ++ObjectIndex) {
    // The object's pieces join into one run of bytes, in offset order.
    const Pieces &Parts = Placed.value()[ObjectIndex];
    uint64_t End = 0;
    for (const Piece &P : Parts) {
      const uint8_t *Mask = Pool + Config.PoolBytes + P.PoolAt;
      for (uint64_t I = 0; I < P.Bytes; ++I)
        if (Recorded(Mask[I]))
          End = P.Start + I + 1;
    }
    uint64_t Sizes[2] = {Capacities[ObjectIndex], align16(End)};
    uint64_t Extent = Sizes[1];
    size_t At = Objects.size();
    Objects.resize(At + sizeof(Sizes) + 2 * Extent);
    std::memcpy(Objects.data() + At, Sizes, sizeof(Sizes));
    uint8_t *RecordedData = Objects.data() + At + sizeof(Sizes);
    uint8_t *RecordedMask = RecordedData + Extent;
    for (const Piece &P : Parts) {
      const uint8_t *Mask = Pool + Config.PoolBytes + P.PoolAt;
      const uint8_t *Input = Mask + Config.PoolBytes;
      for (uint64_t I = 0; I < P.Bytes && P.Start + I < End; ++I)
        if (Recorded(Mask[I])) {
          RecordedData[P.Start + I] = Input[I];
          RecordedMask[P.Start + I] = Mask[I];
        }
    }
  }

  std::ofstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open generated data file '" + Filename + "'");
  Extents E = extents(Config);
  InputGenGPUInputFileHeader Header = {};
  Header.Magic = INPUTGEN_GPU_INPUT_MAGIC;
  Header.Version = INPUTGEN_GPU_FACTORY_VERSION;
  std::memcpy(Header.NumTeams, E.Teams, sizeof(E.Teams));
  std::memcpy(Header.NumThreads, E.Threads, sizeof(E.Threads));
  Header.ObjectCount = Launch.ObjectCount;
  Header.ArgumentBytes = Launch.ArgumentBytes;
  Header.Seed = Config.Seed;
  Header.IntMin = Config.IntMin;
  Header.IntMax = Config.IntMax;
  Header.FloatMin = Config.FloatMin;
  Header.FloatMax = Config.FloatMax;
  Header.GlobalCount = uint32_t(Value.Globals.size());
  File.write(reinterpret_cast<const char *>(&Header), sizeof(Header));
  File.write(reinterpret_cast<const char *>(Rows.data()),
             Rows.size() * sizeof(InputGenGPUFactoryPointerRelation));
  File.write(reinterpret_cast<const char *>(Objects.data()), Objects.size());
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
  LaunchError Failure = inspectLaunchError(Value);
  std::vector<ThreadResult> Results;
  Results.reserve(numGPUThreads(Config));
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slot = slotAt(Value, ThreadIndex);
    if (!Slot.Prepared || !isCanonicalResult(Slot.ResultKind, Slot.ResultBits))
      return invalidSlice(ThreadIndex);
    Results.push_back(
        {Failure.Code && Failure.Thread == ThreadIndex ? Failure.Code : 0,
         ResultKind(Slot.ResultKind),
         {Slot.ResultBits[0], Slot.ResultBits[1]}});
  }
  return Results;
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
