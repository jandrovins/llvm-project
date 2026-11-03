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
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <utility>

namespace inputgen_gpu {
namespace {

struct InputRun {
  uint32_t Offset = 0;
  std::vector<uint8_t> Bytes;
};

struct InputObject {
  std::vector<InputRun> Runs;
};

struct InputThread {
  std::vector<InputObject> Objects;
  std::vector<InputGenGPUFactoryPointerRelation> Relations;
};

struct Record {
  InputGenGPUInputFileHeader Header{};
  std::vector<InputThread> Threads;
};

template <typename... Args>
Error makeError(const char *Format, Args... Values) {
  int Size = std::snprintf(nullptr, 0, Format, Values...);
  if (Size < 0)
    return Error("failed to format InputGen GPU codec error");
  std::string Message(static_cast<size_t>(Size), '\0');
  std::snprintf(Message.data(), Message.size() + 1, Format, Values...);
  return Error(std::move(Message));
}

template <typename T> Error writeValue(FILE *File, const T &Value) {
  if (std::fwrite(&Value, sizeof(Value), 1, File) != 1)
    return Error("failed to write InputGen data");
  return Error();
}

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

Error validateThreadLayout(const InputThread &Thread, uint64_t ArgumentBytes,
                           uint64_t ObjectBytes, uint32_t ObjectsPerThread) {
  if (ArgumentBytes > ObjectBytes || Thread.Objects.empty() ||
      Thread.Objects.size() > ObjectsPerThread ||
      Thread.Relations.size() >= ObjectsPerThread ||
      Thread.Relations.size() + 1 != Thread.Objects.size() || !ObjectsPerThread)
    return Error("invalid InputGen object relationship layout");

  for (const InputGenGPUFactoryPointerRelation &Relation : Thread.Relations) {
    uint64_t OwnerCapacity =
        Relation.OwnerObject == 0 ? ArgumentBytes : ObjectBytes;
    uint64_t TargetCapacity =
        Relation.TargetObject == 0 ? ArgumentBytes : ObjectBytes;
    if (Relation.OwnerObject >= Thread.Objects.size() ||
        Relation.TargetObject >= Thread.Objects.size() ||
        Relation.SlotOffset > OwnerCapacity ||
        sizeof(uint64_t) > OwnerCapacity - Relation.SlotOffset ||
        Relation.TargetOffset > TargetCapacity)
      return Error("invalid InputGen pointer relationship");
  }

  return Error();
}

FactoryConfig configFromHeader(const InputGenGPUInputFileHeader &Header) {
  return FactoryConfig{Header.NumTeams, Header.NumThreads, Header.ObjectBytes,
                       Header.ObjectsPerThread};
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

Error writeRecord(const std::string &Filename, const Record &Storage) {
  FILE *RawFile = std::fopen(Filename.c_str(), "wb");
  if (!RawFile)
    return makeError("failed to open generated data file '%s'",
                     Filename.c_str());
  std::unique_ptr<FILE, int (*)(FILE *)> File(RawFile, &std::fclose);

  if (Error Failure = writeValue(File.get(), Storage.Header))
    return Failure;
  for (const InputThread &Thread : Storage.Threads) {
    InputGenGPUInputFileThreadHeader ThreadHeader{
        static_cast<uint32_t>(Thread.Objects.size()),
        static_cast<uint32_t>(Thread.Relations.size())};
    if (Error Failure = writeValue(File.get(), ThreadHeader))
      return Failure;
    for (const InputObject &Object : Thread.Objects) {
      if (Error Failure =
              writeValue(File.get(), static_cast<uint32_t>(Object.Runs.size())))
        return Failure;
      for (const InputRun &Run : Object.Runs) {
        InputGenGPUInputFileRunHeader RunHeader{
            Run.Offset, static_cast<uint32_t>(Run.Bytes.size())};
        if (Error Failure = writeValue(File.get(), RunHeader))
          return Failure;
        if (!Run.Bytes.empty() &&
            std::fwrite(Run.Bytes.data(), 1, Run.Bytes.size(), File.get()) !=
                Run.Bytes.size())
          return Error("failed to write InputGen data");
      }
    }
    for (const InputGenGPUFactoryPointerRelation &Relation : Thread.Relations)
      if (Error Failure = writeValue(File.get(), Relation))
        return Failure;
  }
  if (std::fclose(File.release()) != 0)
    return Error("failed to close generated InputGen data");
  return Error();
}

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

Result<Record> serializeFactory(const Factory &Value) {
  const FactoryConfig &Config = Value.config();
  Result<InputGenGPUFactoryLayout> LayoutOrErr = computeLayout(Config);
  if (!LayoutOrErr)
    return LayoutOrErr.error();
  const InputGenGPUFactoryLayout &Layout = LayoutOrErr.value();
  const uint8_t *Bytes = Value.data();
  Record Storage;
  Storage.Header = {
      INPUTGEN_GPU_INPUT_MAGIC,     Config.ObjectBytes, 0,
      INPUTGEN_GPU_FACTORY_VERSION, Config.NumTeams,    Config.NumThreads,
      Config.ObjectsPerThread};
  Storage.Threads.resize(Layout.NumThreads);

  for (uint32_t ThreadIndex = 0; ThreadIndex < Layout.NumThreads;
       ++ThreadIndex) {
    uint64_t SliceOffset = inputgenGPUSliceOffset(&Layout, ThreadIndex);
    if (SliceOffset + sizeof(InputGenGPUFactorySliceHeader) > Value.size())
      return Error("factory copy is truncated");
    auto *Slice = reinterpret_cast<const InputGenGPUFactorySliceHeader *>(
        Bytes + SliceOffset);
    if (Slice->Magic != INPUTGEN_GPU_FACTORY_SLICE_MAGIC)
      return makeError("device GPU thread %u has invalid factory magic",
                       ThreadIndex);
    if (Slice->Version != INPUTGEN_GPU_FACTORY_VERSION)
      return makeError("device GPU thread %u has factory version %u",
                       ThreadIndex, Slice->Version);
    if (Slice->Error)
      return makeError("device GPU thread %u reported InputGen factory error "
                       "%u",
                       ThreadIndex, Slice->Error);
    if (Slice->SliceIndex != ThreadIndex)
      return makeError("device GPU thread %u reported slice index %u",
                       ThreadIndex, Slice->SliceIndex);
    if (!Slice->ObjectCount)
      return makeError("device GPU thread %u created no argument object",
                       ThreadIndex);
    if (Slice->ObjectCount > Config.ObjectsPerThread)
      return makeError("device GPU thread %u created %u of %u objects",
                       ThreadIndex, Slice->ObjectCount,
                       Config.ObjectsPerThread);
    if (Slice->RelationCount + 1 != Slice->ObjectCount ||
        Slice->RelationCount >= Config.ObjectsPerThread)
      return makeError("device GPU thread %u has inconsistent pointer "
                       "relations",
                       ThreadIndex);
    if (Slice->ArgumentBytes > Config.ObjectBytes)
      return makeError("device GPU thread %u has invalid fixed object layout",
                       ThreadIndex);
    if (ThreadIndex == 0)
      Storage.Header.ArgumentBytes = Slice->ArgumentBytes;
    else if (Slice->ArgumentBytes != Storage.Header.ArgumentBytes)
      return makeError("device GPU thread %u has inconsistent argument size",
                       ThreadIndex);

    InputThread &Thread = Storage.Threads[ThreadIndex];
    Thread.Objects.reserve(Slice->ObjectCount);
    for (uint32_t ObjectIndex = 0; ObjectIndex < Slice->ObjectCount;
         ++ObjectIndex) {
      uint64_t ObjectOffset = inputgenGPUObjectOffset(&Layout, ObjectIndex);
      if (ObjectOffset > Layout.SliceBytes ||
          Layout.ObjectSlotBytes > Layout.SliceBytes - ObjectOffset)
        return Error("invalid object capacity in device factory");

      const uint8_t *Data = Bytes + SliceOffset + ObjectOffset;
      const uint8_t *Mask = Data + Config.ObjectBytes;
      const uint8_t *Saved = Mask + Config.ObjectBytes;
      InputObject SerializedObject;
      uint64_t Capacity =
          ObjectIndex == 0 ? Slice->ArgumentBytes : Config.ObjectBytes;
      uint32_t Offset = 0;
      while (Offset < Capacity) {
        if (!(Mask[Offset] & INPUTGEN_GPU_MASK_READ) ||
            (Mask[Offset] & INPUTGEN_GPU_MASK_POINTER)) {
          ++Offset;
          continue;
        }
        InputRun Run;
        Run.Offset = Offset;
        while (Offset < Capacity && (Mask[Offset] & INPUTGEN_GPU_MASK_READ) &&
               !(Mask[Offset] & INPUTGEN_GPU_MASK_POINTER)) {
          Run.Bytes.push_back((Mask[Offset] & INPUTGEN_GPU_MASK_WRITTEN)
                                  ? Saved[Offset]
                                  : Data[Offset]);
          ++Offset;
        }
        SerializedObject.Runs.push_back(std::move(Run));
      }
      Thread.Objects.push_back(std::move(SerializedObject));
    }

    uint64_t RelationBytes = uint64_t(Slice->RelationCount) *
                             sizeof(InputGenGPUFactoryPointerRelation);
    if (Layout.RelationTableOffset > Layout.SliceBytes ||
        RelationBytes > Layout.SliceBytes - Layout.RelationTableOffset)
      return Error("invalid pointer relationship table in device factory");
    auto *Relations =
        reinterpret_cast<const InputGenGPUFactoryPointerRelation *>(
            Bytes + SliceOffset + Layout.RelationTableOffset);
    Thread.Relations.reserve(Slice->RelationCount);
    for (uint32_t I = 0; I < Slice->RelationCount; ++I)
      Thread.Relations.push_back(Relations[I]);
    if (Error Failure =
            validateThreadLayout(Thread, Storage.Header.ArgumentBytes,
                                 Config.ObjectBytes, Config.ObjectsPerThread))
      return Failure;
  }
  return Storage;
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
  FactoryConfig Config = configFromHeader(Header);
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
  if (Value.ExecutionMode != Mode::Generate)
    return Error("only a generation factory can be serialized");
  Result<Record> RecordOrErr = serializeFactory(Value);
  if (!RecordOrErr)
    return RecordOrErr.error();
  return writeRecord(Filename, RecordOrErr.value());
}

Result<std::vector<ThreadResult>> inspectThreadResults(const Factory &Value) {
  const FactoryConfig &Config = Value.config();
  Result<InputGenGPUFactoryLayout> LayoutOrErr = computeLayout(Config);
  if (!LayoutOrErr)
    return LayoutOrErr.error();
  const InputGenGPUFactoryLayout &Layout = LayoutOrErr.value();
  if (Layout.TotalBytes != Value.size())
    return Error("factory copy has an invalid size");

  const uint8_t *Bytes = Value.data();
  std::vector<ThreadResult> Results;
  Results.reserve(Layout.NumThreads);
  for (uint32_t ThreadIndex = 0; ThreadIndex < Layout.NumThreads;
       ++ThreadIndex) {
    auto *Slice = reinterpret_cast<const InputGenGPUFactorySliceHeader *>(
        Bytes + inputgenGPUSliceOffset(&Layout, ThreadIndex));
    if (Slice->Magic != INPUTGEN_GPU_FACTORY_SLICE_MAGIC ||
        Slice->Version != INPUTGEN_GPU_FACTORY_VERSION ||
        Slice->SliceIndex != ThreadIndex)
      return makeError("device GPU thread %u has an invalid factory slice",
                       ThreadIndex);
    Results.push_back(
        {ThreadIndex, Slice->Error, Slice->ResultSize, Slice->ResultBits});
  }
  return Results;
}

} // namespace inputgen_gpu
