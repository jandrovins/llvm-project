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
#include <string_view>
#include <utility>

namespace inputgen_gpu {
namespace {

// Read one fixed-size field from the front of a record held in memory.
template <typename T> bool take(std::string_view &Body, T &Value) {
  if (Body.size() < sizeof(T))
    return false;
  std::memcpy(&Value, Body.data(), sizeof(T));
  Body.remove_prefix(sizeof(T));
  return true;
}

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
  uint64_t SliceBytes =
      inputgenGPUObjectOffset(&Header, Config.ObjectsPerThread);
  return Header.NumGPUThreads <= (UINT64_MAX - sizeof(Header)) / SliceBytes;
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

// Walk the threads of a record, whose header was already checked, validating
// every field. With Out set, also fill the factory bytes at Out. A record is
// walked once before its factory is allocated, so a corrupt one is an error
// whatever geometry it claims.
Error walkRecord(std::string_view Body,
                 const InputGenGPUInputFileHeader &Header,
                 const InputGenGPUFactoryHeader &Geometry,
                 const std::string &Filename, uint8_t *Out) {
  const Error Truncated("failed to read InputGen data");
  const Error Invalid("invalid InputGen data file '" + Filename + "'");
  for (uint32_t ThreadIndex = 0; ThreadIndex < Geometry.NumGPUThreads;
       ++ThreadIndex) {
    InputGenGPUInputFileThreadHeader Thread;
    if (!take(Body, Thread))
      return Truncated;
    if (!Thread.ObjectCount || Thread.ObjectCount > Header.ObjectsPerThread ||
        Thread.RelationCount + 1 != Thread.ObjectCount)
      return Invalid;

    uint8_t *SliceStart =
        Out ? Out + inputgenGPUSliceOffset(&Geometry, ThreadIndex) : nullptr;
    if (Out) {
      auto *Slice =
          reinterpret_cast<InputGenGPUFactorySliceHeader *>(SliceStart);
      Slice->ObjectCount = Thread.ObjectCount;
      Slice->RelationCount = Thread.RelationCount;
      Slice->ArgumentBytes = Header.ArgumentBytes;
    }

    for (uint32_t ObjectIndex = 0; ObjectIndex < Thread.ObjectCount;
         ++ObjectIndex) {
      uint32_t NumRuns;
      if (!take(Body, NumRuns))
        return Truncated;
      uint64_t Capacity =
          ObjectIndex == 0 ? Header.ArgumentBytes : Header.ObjectBytes;
      uint32_t PreviousEnd = 0;
      for (uint32_t RunIndex = 0; RunIndex < NumRuns; ++RunIndex) {
        InputGenGPUInputFileRunHeader Run;
        if (!take(Body, Run))
          return Truncated;
        if (Run.Offset > Capacity || Run.Size > Capacity - Run.Offset ||
            Run.Offset < PreviousEnd)
          return Invalid;
        if (Body.size() < Run.Size)
          return Truncated;
        if (Out) {
          uint8_t *Data =
              SliceStart + inputgenGPUObjectOffset(&Geometry, ObjectIndex);
          std::memcpy(Data + Run.Offset, Body.data(), Run.Size);
          std::memset(Data + Header.ObjectBytes + Run.Offset,
                      INPUTGEN_GPU_MASK_READ, Run.Size);
        }
        Body.remove_prefix(Run.Size);
        PreviousEnd = Run.Offset + Run.Size;
      }
    }

    for (uint32_t I = 0; I < Thread.RelationCount; ++I) {
      InputGenGPUFactoryPointerRelation Relation;
      if (!take(Body, Relation))
        return Truncated;
      uint64_t OwnerCapacity =
          Relation.OwnerObject == 0 ? Header.ArgumentBytes : Header.ObjectBytes;
      uint64_t TargetCapacity = Relation.TargetObject == 0
                                    ? Header.ArgumentBytes
                                    : Header.ObjectBytes;
      if (Relation.OwnerObject >= Thread.ObjectCount ||
          Relation.TargetObject >= Thread.ObjectCount ||
          Relation.SlotOffset > OwnerCapacity ||
          sizeof(uint64_t) > OwnerCapacity - Relation.SlotOffset ||
          Relation.TargetOffset > TargetCapacity)
        return Error("invalid InputGen pointer relationship");
      if (Out)
        reinterpret_cast<InputGenGPUFactoryPointerRelation *>(
            SliceStart + sizeof(InputGenGPUFactorySliceHeader))[I] = Relation;
    }
  }
  if (!Body.empty())
    return Error("invalid trailing data in InputGen data file '" + Filename +
                 "'");
  return Error();
}

// Only a thread that reached __ig_prepare_thread writes a valid header. Its
// other fields are in memory user code shares, so the host checks them before
// they index host memory.
bool sliceHeaderIsValid(const InputGenGPUFactorySliceHeader &Slice) {
  return Slice.Magic == INPUTGEN_GPU_FACTORY_SLICE_MAGIC &&
         Slice.Version == INPUTGEN_GPU_FACTORY_VERSION;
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
  std::string_view Body = Buffer;

  InputGenGPUInputFileHeader Header;
  if (!take(Body, Header))
    return Error("failed to read InputGen data");
  if (Header.Magic != INPUTGEN_GPU_INPUT_MAGIC ||
      Header.Version != INPUTGEN_GPU_FACTORY_VERSION)
    return Error("unsupported InputGen data file '" + Filename + "'");
  FactoryConfig Config{Header.NumTeams, Header.NumThreads, Header.ObjectBytes,
                       Header.ObjectsPerThread};
  if (!isValidGeometry(Config) || Header.ArgumentBytes > Header.ObjectBytes)
    return Error("invalid InputGen data file '" + Filename + "'");

  const InputGenGPUFactoryHeader Geometry = makeHeader(Config);
  if (Error Failure = walkRecord(Body, Header, Geometry, Filename, nullptr))
    return Failure;
  Factory Value = makeFactory(Config, INPUTGEN_MODE_REPLAY);
  walkRecord(Body, Header, Geometry, Filename, Value.data());
  return Value;
}

Error writeGenerationRecord(const std::string &Filename, const Factory &Value) {
  const FactoryConfig &Config = Value.Config;
  const InputGenGPUFactoryHeader Geometry = makeHeader(Config);
  InputGenGPUInputFileHeader Header = {
      INPUTGEN_GPU_INPUT_MAGIC,     Config.ObjectBytes, 0,
      INPUTGEN_GPU_FACTORY_VERSION, Config.NumTeams,    Config.NumThreads,
      Config.ObjectsPerThread};

  std::string Buffer(sizeof(Header), '\0');
  auto Append = [&Buffer](const auto &Value) {
    Buffer.append(reinterpret_cast<const char *>(&Value), sizeof(Value));
  };

  for (uint32_t ThreadIndex = 0; ThreadIndex < Geometry.NumGPUThreads;
       ++ThreadIndex) {
    const uint8_t *SliceStart =
        Value.data() + inputgenGPUSliceOffset(&Geometry, ThreadIndex);
    auto &Slice =
        *reinterpret_cast<const InputGenGPUFactorySliceHeader *>(SliceStart);
    if (!sliceHeaderIsValid(Slice))
      return invalidSlice(ThreadIndex);
    if (Slice.Error)
      return Error("device GPU thread " + std::to_string(ThreadIndex) +
                   " reported InputGen factory error " +
                   std::to_string(Slice.Error));
    if (ThreadIndex == 0)
      Header.ArgumentBytes = Slice.ArgumentBytes;
    if (Slice.SliceIndex != ThreadIndex || !Slice.ObjectCount ||
        Slice.ObjectCount > Config.ObjectsPerThread ||
        Slice.RelationCount + 1 != Slice.ObjectCount ||
        Slice.ArgumentBytes > Config.ObjectBytes ||
        Slice.ArgumentBytes != Header.ArgumentBytes)
      return invalidSlice(ThreadIndex);

    Append(InputGenGPUInputFileThreadHeader{Slice.ObjectCount,
                                            Slice.RelationCount});
    for (uint32_t ObjectIndex = 0; ObjectIndex < Slice.ObjectCount;
         ++ObjectIndex) {
      const uint8_t *Data =
          SliceStart + inputgenGPUObjectOffset(&Geometry, ObjectIndex);
      const uint8_t *Mask = Data + Config.ObjectBytes;
      const uint8_t *Saved = Mask + Config.ObjectBytes;
      auto IsInput = [Mask](uint32_t Offset) {
        return (Mask[Offset] & INPUTGEN_GPU_MASK_READ) &&
               !(Mask[Offset] & INPUTGEN_GPU_MASK_POINTER);
      };
      uint64_t Capacity =
          ObjectIndex == 0 ? Slice.ArgumentBytes : Config.ObjectBytes;
      size_t NumRunsAt = Buffer.size();
      uint32_t NumRuns = 0;
      Append(NumRuns);
      for (uint32_t Offset = 0; Offset < Capacity;) {
        if (!IsInput(Offset)) {
          ++Offset;
          continue;
        }
        uint32_t End = Offset;
        while (End < Capacity && IsInput(End))
          ++End;
        Append(InputGenGPUInputFileRunHeader{Offset, End - Offset});
        for (; Offset < End; ++Offset)
          Buffer.push_back(static_cast<char>(
              (Mask[Offset] & INPUTGEN_GPU_MASK_WRITTEN) ? Saved[Offset]
                                                         : Data[Offset]));
        ++NumRuns;
      }
      std::memcpy(&Buffer[NumRunsAt], &NumRuns, sizeof(NumRuns));
    }
    auto *Relations =
        reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(
            SliceStart + sizeof(InputGenGPUFactorySliceHeader));
    for (uint32_t I = 0; I < Slice.RelationCount; ++I)
      Append(Relations[I]);
  }
  Buffer.replace(0, sizeof(Header), reinterpret_cast<const char *>(&Header),
                 sizeof(Header));

  // Never write a record that replay would reject.
  if (Error Failure =
          walkRecord(std::string_view(Buffer).substr(sizeof(Header)), Header,
                     Geometry, Filename, nullptr))
    return Failure;

  std::ofstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open generated data file '" + Filename + "'");
  File.write(Buffer.data(), Buffer.size());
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
    auto &Slice = *reinterpret_cast<const InputGenGPUFactorySliceHeader *>(
        Value.data() + inputgenGPUSliceOffset(&Geometry, ThreadIndex));
    if (!sliceHeaderIsValid(Slice) || Slice.SliceIndex != ThreadIndex)
      return invalidSlice(ThreadIndex);
    Results.push_back(
        {ThreadIndex, Slice.Error, Slice.ResultSize, Slice.ResultBits});
  }
  return Results;
}

} // namespace inputgen_gpu
