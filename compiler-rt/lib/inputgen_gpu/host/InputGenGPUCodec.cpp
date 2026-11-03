//===-- InputGenGPUCodec.cpp - InputGen GPU host codec --------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "inputgen_gpu/InputGenGPUCodec.h"

#include "../inputgen_gpu_runtime_internal.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <utility>

namespace inputgen_gpu {
namespace {

// Reads fixed-size fields from a record held in memory.
struct Cursor {
  const uint8_t *Next;
  const uint8_t *End;

  size_t remaining() const { return static_cast<size_t>(End - Next); }

  template <typename T> bool take(T &Value) {
    if (remaining() < sizeof(T))
      return false;
    std::memcpy(&Value, Next, sizeof(T));
    Next += sizeof(T);
    return true;
  }
};

// Derive the factory layout.  Every offset this file uses comes from here; see
// inputgen_gpu_runtime_internal.h for why it must not be recomputed locally.
Result<InputGenGPUFactoryLayout> computeLayout(const FactoryConfig &Config) {
  InputGenGPUFactoryLayout Layout;
  if (!inputgenGPUComputeLayout(Config.NumTeams, Config.NumThreads,
                                Config.ObjectBytes, Config.ObjectsPerThread,
                                &Layout))
    return Error("invalid InputGen factory layout");
  return Layout;
}

void initializeFactoryHeader(std::vector<uint8_t> &Bytes,
                             const FactoryConfig &Config,
                             const InputGenGPUFactoryLayout &Layout,
                             Mode ExecutionMode) {
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(Bytes.data());
  Header->Magic = INPUTGEN_GPU_FACTORY_SLICE_MAGIC;
  Header->Version = INPUTGEN_GPU_FACTORY_VERSION;
  Header->Mode = static_cast<uint32_t>(ExecutionMode);
  Header->ThreadsPerTeam = Config.NumThreads;
  Header->NumGPUThreads = Layout.NumThreads;
  Header->ObjectsPerThread = Config.ObjectsPerThread;
  Header->ObjectBytes = Config.ObjectBytes;
}

} // namespace

Result<Factory> createGenerationFactory(const FactoryConfig &Config) {
  Result<InputGenGPUFactoryLayout> Layout = computeLayout(Config);
  if (!Layout)
    return Layout.error();
  std::vector<uint8_t> Bytes(Layout.value().TotalBytes, 0);
  initializeFactoryHeader(Bytes, Config, Layout.value(), Mode::Generate);
  return Factory(Mode::Generate, Config, std::move(Bytes));
}

namespace {

// Walk the threads of a record, whose header was already checked, validating
// every field. With Out set, also fill the factory bytes at Out. A record is
// walked once before its factory is allocated, so a corrupt one is an error
// whatever geometry it claims.
Error walkRecord(Cursor Body, const InputGenGPUInputFileHeader &Header,
                 const InputGenGPUFactoryLayout &Layout,
                 const std::string &Filename, uint8_t *Out) {
  const Error Truncated("failed to read InputGen data");
  const Error Invalid("invalid InputGen data file '" + Filename + "'");
  for (uint32_t ThreadIndex = 0; ThreadIndex < Layout.NumThreads;
       ++ThreadIndex) {
    InputGenGPUInputFileThreadHeader Thread;
    if (!Body.take(Thread))
      return Truncated;
    if (!Thread.ObjectCount || Thread.ObjectCount > Header.ObjectsPerThread ||
        Thread.RelationCount + 1 != Thread.ObjectCount)
      return Invalid;

    uint8_t *SliceStart =
        Out ? Out + inputgenGPUSliceOffset(&Layout, ThreadIndex) : nullptr;
    if (Out) {
      auto *Slice =
          reinterpret_cast<InputGenGPUFactorySliceHeader *>(SliceStart);
      Slice->Magic = INPUTGEN_GPU_FACTORY_SLICE_MAGIC;
      Slice->Version = INPUTGEN_GPU_FACTORY_VERSION;
      Slice->SliceIndex = ThreadIndex;
      Slice->ObjectCount = Thread.ObjectCount;
      Slice->RelationCount = Thread.RelationCount;
      Slice->ArgumentBytes = Header.ArgumentBytes;
    }

    for (uint32_t ObjectIndex = 0; ObjectIndex < Thread.ObjectCount;
         ++ObjectIndex) {
      uint32_t NumRuns;
      if (!Body.take(NumRuns))
        return Truncated;
      uint64_t Capacity =
          ObjectIndex == 0 ? Header.ArgumentBytes : Header.ObjectBytes;
      uint32_t PreviousEnd = 0;
      for (uint32_t RunIndex = 0; RunIndex < NumRuns; ++RunIndex) {
        InputGenGPUInputFileRunHeader Run;
        if (!Body.take(Run))
          return Truncated;
        if (Run.Offset > Capacity || Run.Size > Capacity - Run.Offset ||
            Run.Offset < PreviousEnd)
          return Invalid;
        if (Body.remaining() < Run.Size)
          return Truncated;
        if (Out) {
          uint8_t *Data =
              SliceStart + inputgenGPUObjectOffset(&Layout, ObjectIndex);
          std::memcpy(Data + Run.Offset, Body.Next, Run.Size);
          std::memset(Data + Header.ObjectBytes + Run.Offset,
                      INPUTGEN_GPU_MASK_READ, Run.Size);
        }
        Body.Next += Run.Size;
        PreviousEnd = Run.Offset + Run.Size;
      }
    }

    for (uint32_t I = 0; I < Thread.RelationCount; ++I) {
      InputGenGPUFactoryPointerRelation Relation;
      if (!Body.take(Relation))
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
            SliceStart + Layout.RelationTableOffset)[I] = Relation;
    }
  }
  if (Body.remaining())
    return Error("invalid trailing data in InputGen data file '" + Filename +
                 "'");
  return Error();
}

// Only a thread that ran writes a valid header. Its other fields are in memory
// user code shares, so the host checks them before they index host memory.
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
  std::vector<char> Buffer((std::istreambuf_iterator<char>(File)), {});
  const uint8_t *Start = reinterpret_cast<const uint8_t *>(Buffer.data());
  Cursor Body{Start, Start + Buffer.size()};

  InputGenGPUInputFileHeader Header;
  if (!Body.take(Header))
    return Error("failed to read InputGen data");
  if (Header.Magic != INPUTGEN_GPU_INPUT_MAGIC ||
      Header.Version != INPUTGEN_GPU_FACTORY_VERSION)
    return Error("unsupported InputGen data file '" + Filename + "'");
  FactoryConfig Config{Header.NumTeams, Header.NumThreads, Header.ObjectBytes,
                       Header.ObjectsPerThread};
  Result<InputGenGPUFactoryLayout> Layout = computeLayout(Config);
  if (!Layout || Header.ArgumentBytes > Header.ObjectBytes)
    return Error("invalid InputGen data file '" + Filename + "'");

  if (Error Failure =
          walkRecord(Body, Header, Layout.value(), Filename, nullptr))
    return Failure;
  std::vector<uint8_t> Bytes(Layout.value().TotalBytes, 0);
  walkRecord(Body, Header, Layout.value(), Filename, Bytes.data());
  initializeFactoryHeader(Bytes, Config, Layout.value(), Mode::Replay);
  return Factory(Mode::Replay, Config, std::move(Bytes));
}

Error writeGenerationRecord(const std::string &Filename, const Factory &Value) {
  const FactoryConfig &Config = Value.config();
  // The configuration was validated when the factory was created.
  const InputGenGPUFactoryLayout Layout = computeLayout(Config).value();
  InputGenGPUInputFileHeader Header = {
      INPUTGEN_GPU_INPUT_MAGIC,     Config.ObjectBytes, 0,
      INPUTGEN_GPU_FACTORY_VERSION, Config.NumTeams,    Config.NumThreads,
      Config.ObjectsPerThread};

  std::vector<uint8_t> Buffer(sizeof(Header));
  auto Append = [&Buffer](const auto &Value) {
    auto *Bytes = reinterpret_cast<const uint8_t *>(&Value);
    Buffer.insert(Buffer.end(), Bytes, Bytes + sizeof(Value));
  };

  for (uint32_t ThreadIndex = 0; ThreadIndex < Layout.NumThreads;
       ++ThreadIndex) {
    const uint8_t *SliceStart =
        Value.data() + inputgenGPUSliceOffset(&Layout, ThreadIndex);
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
          SliceStart + inputgenGPUObjectOffset(&Layout, ObjectIndex);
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
          Buffer.push_back((Mask[Offset] & INPUTGEN_GPU_MASK_WRITTEN)
                               ? Saved[Offset]
                               : Data[Offset]);
        ++NumRuns;
      }
      std::memcpy(&Buffer[NumRunsAt], &NumRuns, sizeof(NumRuns));
    }
    auto *Relations =
        reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(
            SliceStart + Layout.RelationTableOffset);
    for (uint32_t I = 0; I < Slice.RelationCount; ++I)
      Append(Relations[I]);
  }
  std::memcpy(Buffer.data(), &Header, sizeof(Header));

  // Never write a record that replay would reject.
  Cursor Body{Buffer.data() + sizeof(Header), Buffer.data() + Buffer.size()};
  if (Error Failure = walkRecord(Body, Header, Layout, Filename, nullptr))
    return Failure;

  std::ofstream File(Filename, std::ios::binary);
  if (!File)
    return Error("failed to open generated data file '" + Filename + "'");
  File.write(reinterpret_cast<const char *>(Buffer.data()), Buffer.size());
  File.close();
  if (!File)
    return Error("failed to write InputGen data");
  return Error();
}

Result<std::vector<ThreadResult>> inspectThreadResults(const Factory &Value) {
  // The configuration was validated when the factory was created.
  const InputGenGPUFactoryLayout Layout = computeLayout(Value.config()).value();
  std::vector<ThreadResult> Results;
  Results.reserve(Layout.NumThreads);
  for (uint32_t ThreadIndex = 0; ThreadIndex < Layout.NumThreads;
       ++ThreadIndex) {
    auto &Slice = *reinterpret_cast<const InputGenGPUFactorySliceHeader *>(
        Value.data() + inputgenGPUSliceOffset(&Layout, ThreadIndex));
    if (!sliceHeaderIsValid(Slice) || Slice.SliceIndex != ThreadIndex)
      return invalidSlice(ThreadIndex);
    Results.push_back(
        {ThreadIndex, Slice.Error, Slice.ResultSize, Slice.ResultBits});
  }
  return Results;
}

} // namespace inputgen_gpu
