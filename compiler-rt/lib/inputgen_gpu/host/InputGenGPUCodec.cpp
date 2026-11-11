//===-- InputGenGPUCodec.cpp - InputGen GPU host codec --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "inputgen_gpu/InputGenGPUCodec.h"

#include "../inputgen_gpu_runtime_internal.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace inputgen_gpu {

static_assert(uint32_t(ResultKind::Integer) == INPUTGEN_GPU_VALUE_INTEGER &&
                  uint32_t(ResultKind::Float) == INPUTGEN_GPU_VALUE_FLOAT &&
                  uint32_t(ResultKind::Double) == INPUTGEN_GPU_VALUE_DOUBLE,
              "result kinds are the device's value kinds");

namespace {

uint32_t numGPUThreads(const FactoryConfig &Config) {
  return Config.NumTeams * Config.NumThreads;
}

// Geometry comes from the command line and from records. Object data must be a
// nonzero multiple of eight so the regions of an object slot stay aligned, and
// must fit the 32-bit offsets used by the relation table.
bool isValidGeometry(const FactoryConfig &Config) {
  if (!Config.NumTeams || !Config.NumThreads ||
      Config.NumTeams > UINT32_MAX / Config.NumThreads || !Config.ObjectBytes ||
      Config.ObjectBytes > UINT32_MAX || (Config.ObjectBytes & 7) ||
      !Config.ObjectsPerThread)
    return false;
  uint64_t Storage =
      inputgenGPUObjectOffset(Config.ObjectsPerThread, Config.ObjectBytes, 0);
  if (Config.ObjectsPerThread >
      (UINT64_MAX - Storage) / (3 * Config.ObjectBytes))
    return false;
  return numGPUThreads(Config) <=
         (UINT64_MAX - sizeof(InputGenGPUFactoryHeader)) /
             inputgenGPUSliceBytes(Config.ObjectsPerThread, Config.ObjectBytes);
}

// The device fits integers to the access, so a one-byte access needs a value.
bool isValidIntRange(const FactoryConfig &Config) {
  return Config.IntMin <= Config.IntMax && Config.IntMin <= INT8_MAX &&
         Config.IntMax >= INT8_MIN;
}

// The device generates multiples of 1/16, exact in a float within 2^20 of zero,
// so the range must lie there and hold one.
bool isValidFloatRange(const FactoryConfig &Config) {
  const double Limit = 1 << 20;
  return Config.FloatMin >= -Limit && Config.FloatMax <= Limit &&
         std::ceil(Config.FloatMin * 16) <= std::floor(Config.FloatMax * 16);
}

uint64_t sliceOffset(const FactoryConfig &Config, uint32_t ThreadIndex) {
  return inputgenGPUSliceOffset(Config.ObjectsPerThread, Config.ObjectBytes,
                                ThreadIndex);
}

uint64_t objectOffset(const FactoryConfig &Config, uint32_t ObjectIndex) {
  return inputgenGPUObjectOffset(Config.ObjectsPerThread, Config.ObjectBytes,
                                 ObjectIndex);
}

// Bytes of all the slices, which is what follows the header in a record.
uint64_t allSlicesBytes(const FactoryConfig &Config) {
  return sliceOffset(Config, numGPUThreads(Config)) -
         sizeof(InputGenGPUFactoryHeader);
}

Factory makeFactory(const FactoryConfig &Config, uint32_t Mode) {
  InputGenGPUFactoryHeader Header = {INPUTGEN_GPU_FACTORY_VERSION,
                                     Mode,
                                     Config.NumThreads,
                                     numGPUThreads(Config),
                                     Config.ObjectsPerThread,
                                     Config.ObjectBytes,
                                     Config.Seed,
                                     Config.IntMin,
                                     Config.IntMax,
                                     Config.FloatMin,
                                     Config.FloatMax};
  Factory Value{
      Config, std::vector<uint8_t>(sliceOffset(Config, numGPUThreads(Config)))};
  std::memcpy(Value.data(), &Header, sizeof(Header));
  return Value;
}

} // namespace

Result<Factory> createGenerationFactory(const FactoryConfig &Config) {
  if (!isValidGeometry(Config))
    return Error("invalid InputGen factory layout");
  if (Config.IntMin > Config.IntMax)
    return Error("invalid integer range: minimum " +
                 std::to_string(Config.IntMin) + " is above maximum " +
                 std::to_string(Config.IntMax));
  if (!isValidIntRange(Config))
    return Error("invalid integer range: it must include a value from -128 to "
                 "127");
  if (!isValidFloatRange(Config))
    return Error("invalid floating-point range: it must lie within -1048576 "
                 "and 1048576 and include a multiple of 1/16");
  return makeFactory(Config, INPUTGEN_MODE_GENERATE);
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

// The same for its live relations, given valid counts.
bool hasValidRelations(const FactoryConfig &Config,
                       const InputGenGPUFactorySliceHeader &Slice) {
  auto *Relations = inputgenGPURelations(&Slice);
  for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I) {
    const InputGenGPUFactoryPointerRelation &Relation = Relations[I];
    if (Relation.OwnerObject >= Slice.ObjectCount ||
        Relation.TargetObject >= Slice.ObjectCount)
      return false;
    uint64_t OwnerCapacity = inputgenGPUObjectCapacity(
        &Slice, Config.ObjectBytes, Relation.OwnerObject);
    if (Relation.FieldOffset > OwnerCapacity ||
        sizeof(uint64_t) > OwnerCapacity - Relation.FieldOffset ||
        Relation.TargetOffset >
            inputgenGPUObjectCapacity(&Slice, Config.ObjectBytes,
                                      Relation.TargetObject))
      return false;
  }
  return true;
}

// Whether a slice read from a record is one replay can start from: no thread
// has run in it yet, and its live masks mark only input the object can hold.
bool isValidRecordedSlice(const FactoryConfig &Config,
                          const InputGenGPUFactorySliceHeader &Slice) {
  if (Slice.Prepared || Slice.Error || Slice.ResultKind || Slice.ResultBits ||
      !hasValidCounts(Config, Slice) || !hasValidRelations(Config, Slice))
    return false;
  for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
       ++ObjectIndex) {
    const uint8_t *Mask = reinterpret_cast<const uint8_t *>(&Slice) +
                          objectOffset(Config, ObjectIndex) +
                          Config.ObjectBytes;
    uint64_t Capacity =
        inputgenGPUObjectCapacity(&Slice, Config.ObjectBytes, ObjectIndex);
    for (uint64_t Offset = 0; Offset < Config.ObjectBytes; ++Offset)
      if (Mask[Offset] != INPUTGEN_GPU_BYTE_UNSEEN &&
          (Mask[Offset] != INPUTGEN_GPU_BYTE_INPUT || Offset >= Capacity))
        return false;
  }
  return true;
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
  FactoryConfig Config{
      Header.NumTeams,         Header.NumThreads, Header.ObjectBytes,
      Header.ObjectsPerThread, Header.Seed,       Header.IntMin,
      Header.IntMax,           Header.FloatMin,   Header.FloatMax};
  if (!isValidGeometry(Config) || !isValidIntRange(Config) ||
      !isValidFloatRange(Config))
    return Invalid;

  // Check the size before allocating, so that a corrupt record cannot claim
  // more memory than the file already holds.
  if (Buffer.size() - sizeof(Header) != allSlicesBytes(Config))
    return Invalid;
  Factory Value = makeFactory(Config, INPUTGEN_MODE_REPLAY);
  std::memcpy(Value.data() + sizeof(InputGenGPUFactoryHeader),
              Buffer.data() + sizeof(Header), allSlicesBytes(Config));
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex)
    if (!isValidRecordedSlice(Config, sliceAt(Value, ThreadIndex)))
      return Invalid;
  return Value;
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
    if (!hasValidCounts(Config, Slice))
      return invalidSlice(ThreadIndex);
  }

  // A record is each slice as replay starts it: zero, apart from the counts,
  // the live relations, and each input byte in the data region with its mask.
  std::vector<uint8_t> Body(allSlicesBytes(Config));
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    // Never write a record that replay would reject.
    if (!hasValidRelations(Config, Slice))
      return Error("generated an invalid InputGen record");

    uint8_t *RecordedStart = Body.data() + sliceOffset(Config, ThreadIndex) -
                             sizeof(InputGenGPUFactoryHeader);
    auto *Recorded =
        reinterpret_cast<InputGenGPUFactorySliceHeader *>(RecordedStart);
    Recorded->ObjectCount = Slice.ObjectCount;
    Recorded->ArgumentBytes = Slice.ArgumentBytes;
    std::memcpy(inputgenGPURelations(Recorded), inputgenGPURelations(&Slice),
                (Slice.ObjectCount - 1) *
                    sizeof(InputGenGPUFactoryPointerRelation));

    for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
         ++ObjectIndex) {
      uint64_t ObjectOffset = objectOffset(Config, ObjectIndex);
      const uint8_t *Mask = reinterpret_cast<const uint8_t *>(&Slice) +
                            ObjectOffset + Config.ObjectBytes;
      const uint8_t *Input = Mask + Config.ObjectBytes;
      uint8_t *RecordedData = RecordedStart + ObjectOffset;
      uint8_t *RecordedMask = RecordedData + Config.ObjectBytes;
      uint64_t Capacity =
          inputgenGPUObjectCapacity(&Slice, Config.ObjectBytes, ObjectIndex);
      for (uint64_t Offset = 0; Offset < Capacity; ++Offset) {
        if (Mask[Offset] != INPUTGEN_GPU_BYTE_INPUT)
          continue;
        RecordedData[Offset] = Input[Offset];
        RecordedMask[Offset] = INPUTGEN_GPU_BYTE_INPUT;
      }
    }
  }

  std::ofstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open generated data file '" + Filename + "'");
  InputGenGPUInputFileHeader Header = {INPUTGEN_GPU_INPUT_MAGIC,
                                       Config.ObjectBytes,
                                       INPUTGEN_GPU_FACTORY_VERSION,
                                       Config.NumTeams,
                                       Config.NumThreads,
                                       Config.ObjectsPerThread,
                                       Config.Seed,
                                       Config.IntMin,
                                       Config.IntMax,
                                       Config.FloatMin,
                                       Config.FloatMax};
  File.write(reinterpret_cast<const char *>(&Header), sizeof(Header));
  File.write(reinterpret_cast<const char *>(Body.data()), Body.size());
  File.close();
  if (!File)
    return Error("failed to write InputGen data");
  return Error();
}

Result<std::vector<ThreadResult>> inspectThreadResults(const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  std::vector<ThreadResult> Results;
  Results.reserve(numGPUThreads(Config));
  for (uint32_t ThreadIndex = 0; ThreadIndex < numGPUThreads(Config);
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, ThreadIndex);
    // User code shares this memory, so the kind may be anything.
    if (!Slice.Prepared || Slice.ResultKind > INPUTGEN_GPU_VALUE_DOUBLE)
      return invalidSlice(ThreadIndex);
    Results.push_back(
        {Slice.Error, ResultKind(Slice.ResultKind), Slice.ResultBits});
  }
  return Results;
}

} // namespace inputgen_gpu
