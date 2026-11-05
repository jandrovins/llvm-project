//===-- InputGenGPUCodec.cpp - InputGen GPU host codec --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "inputgen_gpu/InputGenGPUCodec.h"

#include "../inputgen_gpu_runtime_internal.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <utility>

namespace inputgen_gpu {
namespace {

// The factory header for a geometry. Offsets on the host come from this rather
// than from the header in a factory's bytes, which comes back from the device,
// where user code shares that memory.
InputGenGPUFactoryHeader makeHeader(const FactoryConfig &Config,
                                    uint32_t Mode = 0) {
  return {INPUTGEN_GPU_FACTORY_SLICE_MAGIC,
          INPUTGEN_GPU_FACTORY_VERSION,
          Mode,
          Config.NumThreads,
          Config.NumTeams * Config.NumThreads,
          Config.ObjectsPerThread,
          Config.ObjectBytes};
}

// Geometry comes from the command line and from records. Object data must be a
// nonzero multiple of eight so the regions of a slot stay aligned, and must fit
// the 32-bit offsets used by the relation table.
bool isValidGeometry(const FactoryConfig &Config) {
  if (!Config.NumTeams || !Config.NumThreads ||
      Config.NumTeams > UINT32_MAX / Config.NumThreads || !Config.ObjectBytes ||
      Config.ObjectBytes > UINT32_MAX || (Config.ObjectBytes & 7) ||
      !Config.ObjectsPerThread)
    return false;
  InputGenGPUFactoryHeader Header = makeHeader(Config);
  uint64_t Storage = inputgenGPUObjectOffset(&Header, 0);
  if (Config.ObjectsPerThread >
      (UINT64_MAX - Storage) / (3 * Config.ObjectBytes))
    return false;
  return Header.NumGPUThreads <=
         (UINT64_MAX - sizeof(Header)) / inputgenGPUSliceBytes(&Header);
}

Factory makeFactory(const FactoryConfig &Config, uint32_t Mode) {
  InputGenGPUFactoryHeader Header = makeHeader(Config, Mode);
  Factory Value{Config, std::vector<uint8_t>(inputgenGPUSliceOffset(
                            &Header, Header.NumGPUThreads))};
  std::memcpy(Value.data(), &Header, sizeof(Header));
  return Value;
}

} // namespace

Result<Factory> createGenerationFactory(const FactoryConfig &Config) {
  if (!isValidGeometry(Config))
    return Error("invalid InputGen factory layout");
  return makeFactory(Config, INPUTGEN_MODE_GENERATE);
}

namespace {

const InputGenGPUFactorySliceHeader &
sliceAt(const Factory &Value, const InputGenGPUFactoryHeader &Geometry,
        uint32_t ThreadIndex) {
  return *reinterpret_cast<const InputGenGPUFactorySliceHeader *>(
      Value.data() + inputgenGPUSliceOffset(&Geometry, ThreadIndex));
}

uint64_t objectCapacity(const FactoryConfig &Config,
                        const InputGenGPUFactorySliceHeader &Slice,
                        uint32_t ObjectIndex) {
  return ObjectIndex == 0 ? Slice.ArgumentBytes : Config.ObjectBytes;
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
  auto *Relations =
      reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(&Slice + 1);
  for (uint32_t I = 0; I + 1 < Slice.ObjectCount; ++I) {
    const InputGenGPUFactoryPointerRelation &Relation = Relations[I];
    if (Relation.OwnerObject >= Slice.ObjectCount ||
        Relation.TargetObject >= Slice.ObjectCount)
      return false;
    uint64_t OwnerCapacity =
        objectCapacity(Config, Slice, Relation.OwnerObject);
    if (Relation.SlotOffset > OwnerCapacity ||
        sizeof(uint64_t) > OwnerCapacity - Relation.SlotOffset ||
        Relation.TargetOffset >
            objectCapacity(Config, Slice, Relation.TargetObject))
      return false;
  }
  return true;
}

// Whether a slice read from a record is one replay can start from: no thread
// has run in it yet, and its live masks mark only input the object can hold.
bool isValidRecordedSlice(const FactoryConfig &Config,
                          const InputGenGPUFactoryHeader &Geometry,
                          const InputGenGPUFactorySliceHeader &Slice) {
  if (Slice.Magic || Slice.Error || Slice.ResultSize || Slice.ResultBits ||
      !hasValidCounts(Config, Slice) || !hasValidRelations(Config, Slice))
    return false;
  for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
       ++ObjectIndex) {
    const uint8_t *Mask = reinterpret_cast<const uint8_t *>(&Slice) +
                          inputgenGPUObjectOffset(&Geometry, ObjectIndex) +
                          Config.ObjectBytes;
    uint64_t Capacity = objectCapacity(Config, Slice, ObjectIndex);
    for (uint64_t Offset = 0; Offset < Config.ObjectBytes; ++Offset)
      if (Mask[Offset] != INPUTGEN_GPU_BYTE_UNSEEN &&
          (Mask[Offset] != INPUTGEN_GPU_BYTE_INPUT || Offset >= Capacity))
        return false;
  }
  return true;
}

// Bytes of all the slices, which is what follows the header in a record.
uint64_t sliceBytes(const InputGenGPUFactoryHeader &Geometry) {
  return inputgenGPUSliceOffset(&Geometry, Geometry.NumGPUThreads) -
         sizeof(InputGenGPUFactoryHeader);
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
  FactoryConfig Config{Header.NumTeams, Header.NumThreads, Header.ObjectBytes,
                       Header.ObjectsPerThread};
  if (!isValidGeometry(Config))
    return Invalid;

  // Check the size before allocating, so that a corrupt record cannot claim more
  // memory than the file already holds.
  const InputGenGPUFactoryHeader Geometry = makeHeader(Config);
  if (Buffer.size() - sizeof(Header) != sliceBytes(Geometry))
    return Invalid;
  Factory Value = makeFactory(Config, INPUTGEN_MODE_REPLAY);
  std::memcpy(Value.data() + sizeof(InputGenGPUFactoryHeader),
              Buffer.data() + sizeof(Header), sliceBytes(Geometry));
  for (uint32_t ThreadIndex = 0; ThreadIndex < Geometry.NumGPUThreads;
       ++ThreadIndex)
    if (!isValidRecordedSlice(Config, Geometry,
                              sliceAt(Value, Geometry, ThreadIndex)))
      return Invalid;
  return Value;
}

Error writeGenerationRecord(const std::string &Filename, const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  const InputGenGPUFactoryHeader Geometry = makeHeader(Config);

  // Only a thread that reached __ig_prepare_thread writes the magic. The other
  // fields are in memory user code shares. A reported error wins.
  for (uint32_t ThreadIndex = 0; ThreadIndex < Geometry.NumGPUThreads;
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, Geometry, ThreadIndex);
    if (Slice.Magic != INPUTGEN_GPU_FACTORY_SLICE_MAGIC)
      return invalidSlice(ThreadIndex);
    if (Slice.Error)
      return Error("device GPU thread " + std::to_string(ThreadIndex) +
                   " reported InputGen factory error " +
                   std::to_string(Slice.Error));
    if (!hasValidCounts(Config, Slice))
      return invalidSlice(ThreadIndex);
  }

  // A record is each slice as replay starts it: zero, apart from the counts, the
  // live relations, and each input byte in the data region with its mask.
  std::vector<uint8_t> Body(sliceBytes(Geometry));
  for (uint32_t ThreadIndex = 0; ThreadIndex < Geometry.NumGPUThreads;
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, Geometry, ThreadIndex);
    // Never write a record that replay would reject.
    if (!hasValidRelations(Config, Slice))
      return Error("generated an invalid InputGen record");

    uint8_t *RecordedStart = Body.data() +
                             inputgenGPUSliceOffset(&Geometry, ThreadIndex) -
                             sizeof(InputGenGPUFactoryHeader);
    auto *Recorded =
        reinterpret_cast<InputGenGPUFactorySliceHeader *>(RecordedStart);
    Recorded->ObjectCount = Slice.ObjectCount;
    Recorded->ArgumentBytes = Slice.ArgumentBytes;
    std::memcpy(Recorded + 1, &Slice + 1,
                (Slice.ObjectCount - 1) *
                    sizeof(InputGenGPUFactoryPointerRelation));

    for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
         ++ObjectIndex) {
      uint64_t ObjectOffset = inputgenGPUObjectOffset(&Geometry, ObjectIndex);
      const uint8_t *Mask = reinterpret_cast<const uint8_t *>(&Slice) +
                            ObjectOffset + Config.ObjectBytes;
      const uint8_t *Input = Mask + Config.ObjectBytes;
      uint8_t *RecordedData = RecordedStart + ObjectOffset;
      uint8_t *RecordedMask = RecordedData + Config.ObjectBytes;
      uint64_t Capacity = objectCapacity(Config, Slice, ObjectIndex);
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
  InputGenGPUInputFileHeader Header = {
      INPUTGEN_GPU_INPUT_MAGIC,     Config.ObjectBytes, INPUTGEN_GPU_FACTORY_VERSION,
      Config.NumTeams,              Config.NumThreads,  Config.ObjectsPerThread};
  File.write(reinterpret_cast<const char *>(&Header), sizeof(Header));
  File.write(reinterpret_cast<const char *>(Body.data()), Body.size());
  File.close();
  if (!File)
    return Error("failed to write InputGen data");
  return Error();
}

Result<std::vector<ThreadResult>> inspectThreadResults(const Factory &Value) {
  const InputGenGPUFactoryHeader Geometry = makeHeader(Value.Config);
  std::vector<ThreadResult> Results;
  Results.reserve(Geometry.NumGPUThreads);
  for (uint32_t ThreadIndex = 0; ThreadIndex < Geometry.NumGPUThreads;
       ++ThreadIndex) {
    auto &Slice = sliceAt(Value, Geometry, ThreadIndex);
    if (Slice.Magic != INPUTGEN_GPU_FACTORY_SLICE_MAGIC)
      return invalidSlice(ThreadIndex);
    Results.push_back({Slice.Error, Slice.ResultSize, Slice.ResultBits});
  }
  return Results;
}

} // namespace inputgen_gpu
