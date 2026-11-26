//===- llvm-inputgen-gpu.cpp - Launch InputGen GPU entry kernels ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Launch a prebuilt direct-entry InputGen GPU image through liboffload.
// compiler-rt's host codec owns the factory and input-record representations;
// this tool owns command-line policy and the launch.
//
// A program has two images. The generate image is instrumented: generate
// fabricates and records its input, and replay-checked replays a record with
// every access checked. The replay image is the program's own code, which
// replay runs on a record.
//
//===----------------------------------------------------------------------===//

#include "OffloadAPI.h"

#include "inputgen_gpu/InputGenGPUCodec.h"

#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/SmallString.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/bit.h"
#include "llvm/Demangle/Demangle.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Format.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>

using namespace llvm;

namespace {

// Each image has two kernels, launched in order: the first checks the image's
// input globals against the factory and gives their addresses, and in the
// replay image also puts the recorded pointers in place; the second runs the
// program. Between them the host writes the input globals.
constexpr StringLiteral SetupName = "__ig_setup";
constexpr StringLiteral InputGenGPUEntryPointName = "__ig_entry";
constexpr StringLiteral ReplaySetupName = "__ig_replay_setup";
constexpr StringLiteral ReplayEntryPointName = "__ig_replay_entry";
// The generate image's description of its input globals.
constexpr StringLiteral GlobalLayoutName = "__ig_global_layout";
// The generate image's by-value slot table, INPUTGEN_GPU_BYVAL_SLOTS_NAME in
// the runtime.
constexpr StringLiteral ByValSlotsName = "__ig_byval_slots";
// How many by-value arguments the replay image takes, which it always holds.
constexpr StringLiteral ByValCountName = "__ig_byval_count";
// Both images' copy of the entry function's name, NUL-terminated.
constexpr StringLiteral EntryNameGlobalName = "__ig_entry_name";

cl::opt<std::string> ModeArg(cl::Positional,
                             cl::desc("<generate|replay|replay-checked>"),
                             cl::Required);
cl::opt<std::string> ImageFilename(cl::Positional, cl::desc("<image>"),
                                   cl::Required);
cl::opt<std::string>
    InputGenDataFilename("inputgen-data",
                         cl::desc("File to write generated input to, or read "
                                  "replay input from"));

// Replay uses the geometry and capacity that were recorded. Each geometry
// option is X[,Y[,Z]]; a missing extent, or 0, is 1.
cl::opt<std::string>
    NumTeamsOpt("num-teams",
                cl::desc("Teams to launch when generating, as X[,Y[,Z]]"));
cl::opt<std::string>
    NumThreadsOpt("num-threads",
                  cl::desc("Threads per team when generating, as X[,Y[,Z]]"));
cl::opt<uint64_t> ObjectBytesOpt(
    "object-bytes",
    cl::desc("First capacity of each object, and the most argument bytes, a "
             "multiple of 16: an object grows in the launch, each new piece "
             "doubling what it holds; when the largest pool runs out, or an "
             "access across two pieces apart in the pool needs a larger first "
             "piece, generation runs again with the largest pool shared out "
             "among twice the most objects a run needed, at least 16, but "
             "with first pieces no smaller than any object needed"),
    cl::init(1024));
cl::opt<uint64_t> PoolBytesOpt(
    "pool-bytes",
    cl::desc("Bytes of the pool that holds every object of the launch, a "
             "multiple of 16; a pool smaller than --max-pool-bytes that runs "
             "out is an error (default: the most the factory may take: half "
             "the device's memory, at most 6 GiB, less the factory's other "
             "parts, shared among the pool's three regions; at most "
             "--max-pool-bytes)"),
    cl::init(0));
cl::opt<uint64_t> MaxPoolBytesOpt(
    "max-pool-bytes",
    cl::desc("The largest pool: generation runs again with a pool this large "
             "when it runs out (a smaller pool that runs out is an error), an "
             "access past this many bytes of an object is an error, and a "
             "replay rejects a record whose objects need more, a multiple of "
             "16 (default: the default first pool, at least the first pool; "
             "for a replay, 2 GiB)"),
    cl::init(0));
cl::opt<uint32_t> MaxObjectsOpt(
    "max-objects",
    cl::desc("Objects of the launch, which every GPU thread shares, including "
             "the argument object"),
    cl::init(1024));
cl::opt<uint64_t>
    SeedOpt("seed",
            cl::desc("Seed of generated values, the same for every GPU thread"),
            cl::init(0));
cl::opt<int64_t> IntMinOpt("int-min",
                           cl::desc("Smallest generated integer, inclusive"),
                           cl::init(inputgen_gpu::FactoryConfig().IntMin));
cl::opt<int64_t> IntMaxOpt("int-max",
                           cl::desc("Largest generated integer, inclusive"),
                           cl::init(inputgen_gpu::FactoryConfig().IntMax));
cl::opt<double>
    FloatMinOpt("float-min",
                cl::desc("Smallest generated float or double, inclusive"),
                cl::init(inputgen_gpu::FactoryConfig().FloatMin));
cl::opt<double>
    FloatMaxOpt("float-max",
                cl::desc("Largest generated float or double, inclusive"),
                cl::init(inputgen_gpu::FactoryConfig().FloatMax));
cl::opt<bool> ReportMemoryOpt(
    "report-memory",
    cl::desc("Print, for each run, the factory's size on the device, its pool, "
             "and the bytes copied to and from the device, to standard "
             "error"));
cl::opt<bool> TimeKernelsOpt(
    "time-kernels",
    cl::desc("Print each kernel launch's GPU time, from liboffload's profiling "
             "events, to standard error"));

// Report a failure, and give the tool's exit code.
int fail(const Twine &Message) {
  WithColor::error(errs(), "llvm-inputgen-gpu") << Message << "\n";
  return 1;
}

// Report a failed liboffload call, with liboffload's reason.
int fail(const Twine &Message, ol_result_t Result) {
  return fail(Message + ": " + Result->Details);
}

// Read a geometry option, X[,Y[,Z]], into its X, Y and Z extents; a missing
// extent, or 0, is 1.
bool readExtents(StringRef Option, uint32_t &X, uint32_t &Y, uint32_t &Z) {
  SmallVector<StringRef, 3> Values;
  if (!Option.empty())
    Option.split(Values, ',');
  if (Values.size() > 3)
    return false;
  uint32_t *Extents[3] = {&X, &Y, &Z};
  for (size_t I = 0; I < 3; ++I) {
    uint32_t Extent = 1;
    if (I < Values.size() && Values[I].getAsInteger(10, Extent))
      return false;
    *Extents[I] = std::max(Extent, 1u);
  }
  return true;
}

// The bytes of a global of the loaded image, found by name.
inputgen_gpu::Result<std::vector<uint8_t>>
readSymbol(ol_program_handle_t Program, ol_device_handle_t Device,
           StringRef Name) {
  ol_symbol_handle_t Symbol;
  void *Address;
  size_t Size;
  if (olGetSymbol(Program, Name.data(), OL_SYMBOL_KIND_GLOBAL_VARIABLE,
                  &Symbol) ||
      olGetSymbolInfo(Symbol, OL_SYMBOL_INFO_GLOBAL_VARIABLE_ADDRESS,
                      sizeof(Address), &Address) ||
      olGetSymbolInfo(Symbol, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE, sizeof(Size),
                      &Size))
    return inputgen_gpu::Error("not found");
  std::vector<uint8_t> Bytes(Size);
  if (ol_result_t Result =
          olMemcpy(/*Queue=*/nullptr, Bytes.data(),
                   /*DstDevice=*/nullptr, Address, Device, Size))
    return inputgen_gpu::Error(std::string("failed to read it: ") +
                               Result->Details);
  return Bytes;
}

// Whether the generate image's input globals are the record's: the same
// names, each with its size and address space, in any order. The first
// difference, if not.
std::optional<std::string>
compareInputGlobals(const std::vector<inputgen_gpu::InputGlobal> &Recorded,
                    const std::vector<inputgen_gpu::InputGlobal> &Image) {
  auto Find = [](const std::vector<inputgen_gpu::InputGlobal> &Globals,
                 const std::string &Name) -> const inputgen_gpu::InputGlobal * {
    for (const inputgen_gpu::InputGlobal &Global : Globals)
      if (Global.Name == Name)
        return &Global;
    return nullptr;
  };
  for (const inputgen_gpu::InputGlobal &Global : Recorded) {
    const inputgen_gpu::InputGlobal *Match = Find(Image, Global.Name);
    if (!Match)
      return "input global '" + Global.Name +
             "' of the record is not an input global of image '" +
             ImageFilename +
             "': it is missing, has an initializer, or the program writes it";
    if (Match->Bytes.size() != Global.Bytes.size() ||
        Match->AddressSpace != Global.AddressSpace)
      return "input global '" + Global.Name + "' of the record has " +
             std::to_string(Global.Bytes.size()) + " bytes, and " +
             std::to_string(Match->Bytes.size()) + " in image '" +
             ImageFilename + "'";
  }
  for (const inputgen_gpu::InputGlobal &Global : Image)
    if (!Find(Recorded, Global.Name))
      return "image '" + ImageFilename + "' has input global '" + Global.Name +
             "', which the record does not hold";
  return std::nullopt;
}

// Write each input global's bytes: at the address the setup kernel gave, or,
// where a kernel cannot take its address (NVPTX constant memory), found by
// name, which the image exports.
int writeInputGlobals(ol_program_handle_t Program, ol_device_handle_t Device,
                      const std::vector<inputgen_gpu::InputGlobal> &Globals,
                      const std::vector<uint64_t> &Addresses) {
  for (size_t I = 0; I < Globals.size(); ++I) {
    const inputgen_gpu::InputGlobal &Global = Globals[I];
    void *Address = reinterpret_cast<void *>(uintptr_t(Addresses[I]));
    if (!Address) {
      ol_symbol_handle_t Symbol;
      size_t Size;
      if (ol_result_t Result =
              olGetSymbol(Program, Global.Name.c_str(),
                          OL_SYMBOL_KIND_GLOBAL_VARIABLE, &Symbol))
        return fail("failed to find input global '" + Global.Name +
                        "' in image '" + ImageFilename + "'",
                    Result);
      if (olGetSymbolInfo(Symbol, OL_SYMBOL_INFO_GLOBAL_VARIABLE_ADDRESS,
                          sizeof(Address), &Address) ||
          olGetSymbolInfo(Symbol, OL_SYMBOL_INFO_GLOBAL_VARIABLE_SIZE,
                          sizeof(Size), &Size) ||
          Size != Global.Bytes.size())
        return fail("input global '" + Global.Name + "' of image '" +
                    ImageFilename + "' does not have the recorded size");
    }
    if (ol_result_t Result =
            olMemcpy(/*Queue=*/nullptr, Address, Device, Global.Bytes.data(),
                     /*SrcDevice=*/nullptr, Global.Bytes.size()))
      return fail("failed to write input global '" + Global.Name + "'", Result);
  }
  return 0;
}

// Read the generation options into Config, or give the error.
std::optional<std::string>
readGenerationConfig(inputgen_gpu::FactoryConfig &Config) {
  // The last of repeated options would win silently, which hides a mistake.
  for (const cl::opt<std::string> *Geometry : {&NumTeamsOpt, &NumThreadsOpt})
    if (Geometry->getNumOccurrences() > 1)
      return ("--" + Geometry->ArgStr + " may be given only once").str();
  if (!readExtents(NumTeamsOpt, Config.NumTeamsX, Config.NumTeamsY,
                   Config.NumTeamsZ))
    return "--num-teams takes X[,Y[,Z]], not '" + NumTeamsOpt + "'";
  if (!readExtents(NumThreadsOpt, Config.NumThreadsX, Config.NumThreadsY,
                   Config.NumThreadsZ))
    return "--num-threads takes X[,Y[,Z]], not '" + NumThreadsOpt + "'";
  Config.ObjectBytes = ObjectBytesOpt;
  Config.MaxObjects = MaxObjectsOpt;
  if (PoolBytesOpt.getNumOccurrences() && !PoolBytesOpt)
    return "--pool-bytes must be a nonzero multiple of 16";
  Config.PoolBytes = PoolBytesOpt;
  if (MaxPoolBytesOpt.getNumOccurrences() && !MaxPoolBytesOpt)
    return "--max-pool-bytes must be a nonzero multiple of 16";
  Config.MaxPoolBytes = MaxPoolBytesOpt;
  Config.Seed = SeedOpt;
  Config.IntMin = IntMinOpt;
  Config.IntMax = IntMaxOpt;
  Config.FloatMin = FloatMinOpt;
  Config.FloatMax = FloatMaxOpt;
  return std::nullopt;
}

int runInputGenGPU() {
  if (ModeArg != "generate" && ModeArg != "replay" &&
      ModeArg != "replay-checked")
    return fail("invalid mode '" + ModeArg +
                "'; expected 'generate', 'replay' or 'replay-checked'");
  bool IsGenerate = ModeArg == "generate";
  // Replay runs the replay image; the other two run the generate image.
  bool IsNativeReplay = ModeArg == "replay";

  SmallString<256> DataFilename(InputGenDataFilename);
  if (DataFilename.empty()) {
    DataFilename = ImageFilename;
    sys::path::replace_extension(DataFilename, "inputgen");
  }

  // Read the options, or the recording for replay, which ignores the options,
  // so they need not even parse. Generation creates its factory once it has
  // the image's input globals.
  inputgen_gpu::FactoryConfig Config;
  inputgen_gpu::Factory HostFactory;
  if (IsGenerate) {
    if (std::optional<std::string> Error = readGenerationConfig(Config))
      return fail(*Error);
    if (inputgen_gpu::Error Invalid =
            inputgen_gpu::validateGenerationConfig(Config))
      return fail(Invalid.message());
  } else {
    // Of the generation options, a replay reads only the largest pool, which
    // bounds what a record may make it allocate.
    if (MaxPoolBytesOpt.getNumOccurrences() &&
        (!MaxPoolBytesOpt || MaxPoolBytesOpt % 16))
      return fail("--max-pool-bytes must be a nonzero multiple of 16");
    auto FactoryOrErr = inputgen_gpu::createReplayFactory(
        DataFilename.str().str(), MaxPoolBytesOpt);
    if (!FactoryOrErr)
      return fail(FactoryOrErr.error().message());
    HostFactory = std::move(FactoryOrErr).value();
  }
  // A replay's objects as the record gives them, before the program, which
  // may overwrite the device's table, runs.
  std::optional<inputgen_gpu::ObjectLayout> Objects;
  if (!IsGenerate) {
    auto Layout = inputgen_gpu::describeObjects(HostFactory);
    if (!Layout)
      return fail(Layout.error().message());
    Objects = std::move(Layout).value();
  }
  // Nothing checks the program's own code as it runs, so the record must be one
  // it can start from.
  if (IsNativeReplay)
    if (inputgen_gpu::Error Failure =
            inputgen_gpu::checkNativeReplay(HostFactory))
      return fail(Failure.message());

  auto ImageBuffer = MemoryBuffer::getFile(ImageFilename, /*IsText=*/false,
                                           /*RequiresNullTerminator=*/false);
  if (!ImageBuffer)
    return fail("failed to read image file '" + ImageFilename + "'");
  const char *Image = (*ImageBuffer)->getBufferStart();
  size_t ImageSize = (*ImageBuffer)->getBufferSize();

  // Nothing below is released: liboffload shuts itself down when the process
  // exits, and releasing it by hand after a kernel fault only adds errors.
  if (ol_result_t Result = olInit(nullptr))
    return fail("failed to initialize liboffload", Result);

  // Use the first device that can run the image.
  ol_device_handle_t Device = nullptr;
  if (ol_result_t Result = olIterateCompatibleDevices(
          Image, ImageSize,
          [](ol_device_handle_t Compatible, void *UserData) {
            *static_cast<ol_device_handle_t *>(UserData) = Compatible;
            return false;
          },
          &Device))
    return fail("failed to look for a device", Result);
  if (!Device)
    return fail("no device is compatible with image '" + ImageFilename + "'");

  ol_context_handle_t Context;
  if (ol_result_t Result = olCreateContext(1, &Device, &Context))
    return fail("failed to create a context on the device", Result);
  // To time the kernels, each launch goes on this queue between two profiling
  // events. Without it, a launch with no queue returns when the kernel has
  // finished.
  // The factory is zeroed on the device through it too, before anything else
  // touches the allocation.
  ol_queue_handle_t Queue = nullptr;
  if (ol_result_t Result = olCreateQueue(Context, Device, &Queue))
    return fail("failed to create a queue on the device", Result);
  // The device's memory, which bounds the default pool.
  uint64_t DeviceBytes = 0;
  if (ol_result_t Result =
          olGetDeviceInfo(Device, OL_DEVICE_INFO_GLOBAL_MEM_SIZE,
                          sizeof(DeviceBytes), &DeviceBytes))
    return fail("failed to read the device's memory size", Result);
  // The entry function's name, demangled, which the timing lines give, and
  // how many times generation ran again for memory, and why, last.
  std::string EntryName;
  unsigned Relaunches = 0;
  StringRef RelaunchReason;
  // What the runs of this generation have shown about the memory it needs.
  inputgen_gpu::MemoryNeeds Needs;
  // Generation runs again while the launch's first error is one more memory
  // fixes, the pool running out (error 8) or an access needing larger objects
  // (error 9): with the largest pool, and objects that leave room for twice
  // the objects needed so far but hold every object needed so far
  // (inputgen_gpu::retryConfig). Each run loads the image again, so that the
  // program's globals start as they were, on a new factory, freeing the last
  // one's.
  for (;;) {
    ol_program_handle_t Program;
    if (ol_result_t Result =
            olCreateProgram(Context, Device, Image, ImageSize, &Program))
      return fail("failed to load image '" + ImageFilename + "'", Result);
    // Find the kernels this mode launches before anything runs or is written, so
    // that the wrong image of a program fails here.
    SmallVector<StringLiteral, 2> KernelNames;
    if (IsNativeReplay)
      KernelNames = {ReplaySetupName, ReplayEntryPointName};
    else
      KernelNames = {SetupName, InputGenGPUEntryPointName};
    SmallVector<ol_symbol_handle_t, 2> Kernels;
    for (StringLiteral Name : KernelNames) {
      ol_symbol_handle_t Kernel;
      ol_result_t Result =
          olGetSymbol(Program, Name.data(), OL_SYMBOL_KIND_KERNEL, &Kernel);
      if (!Result) {
        Kernels.push_back(Kernel);
        continue;
      }
      // A generate image without input globals has no setup kernel.
      if (Name == SetupName) {
        Kernels.push_back(nullptr);
        continue;
      }
      // Say so when the image is the program's other one.
      ol_symbol_handle_t Other;
      if (!olGetSymbol(
              Program,
              (IsNativeReplay ? InputGenGPUEntryPointName : ReplayEntryPointName)
                  .data(),
              OL_SYMBOL_KIND_KERNEL, &Other))
        return fail("image '" + ImageFilename + "' is a " +
                    (IsNativeReplay ? "generate" : "replay") + " image; " +
                    ModeArg + " needs the " +
                    (IsNativeReplay ? "replay image, and replay-checked "
                                      "replays with the generate image"
                                    : "generate image"));
      return fail("failed to find kernel '" + Name + "' in image '" +
                      ImageFilename + "'",
                  Result);
    }
    // The program's own code copies each by-value struct from the object the
    // record gives it, so the record must give it one large enough.
    if (IsNativeReplay) {
      auto CountOrErr = readSymbol(Program, Device, ByValCountName);
      if (!CountOrErr || CountOrErr.value().size() != sizeof(uint32_t))
        return fail("failed to read the by-value argument count '" +
                    ByValCountName + "' of image '" + ImageFilename + "'" +
                    (CountOrErr ? "" : ": " + CountOrErr.error().message()));
      uint32_t Count;
      std::memcpy(&Count, CountOrErr.value().data(), sizeof(Count));
      std::vector<uint8_t> Table;
      if (Count) {
        auto TableOrErr = readSymbol(Program, Device, ByValSlotsName);
        if (!TableOrErr)
          return fail("failed to read the by-value table '" + ByValSlotsName +
                      "' of image '" + ImageFilename +
                      "': " + TableOrErr.error().message());
        Table = std::move(TableOrErr).value();
      }
      if (inputgen_gpu::Error Failure =
              inputgen_gpu::checkNativeByValues(*Objects, Table, Count))
        return fail(Failure.message());
    }
    if (TimeKernelsOpt && EntryName.empty()) {
      auto NameOrErr = readSymbol(Program, Device, EntryNameGlobalName);
      if (!NameOrErr)
        return fail("failed to read the entry function's name '" +
                    EntryNameGlobalName + "' of image '" + ImageFilename +
                    "': " + NameOrErr.error().message());
      const std::vector<uint8_t> &Bytes = NameOrErr.value();
      EntryName = demangle(std::string(
          Bytes.begin(), std::find(Bytes.begin(), Bytes.end(), uint8_t(0))));
    }

    // The generate image's input globals: generated for generation, and for
    // checked replay the same globals the record holds, by name and size.
    // An image without the layout has no input globals.
    if (!IsNativeReplay) {
      std::vector<inputgen_gpu::InputGlobal> Globals;
      if (auto LayoutOrErr = readSymbol(Program, Device, GlobalLayoutName)) {
        auto GlobalsOrErr = inputgen_gpu::generateInputGlobals(
            LayoutOrErr.value(), IsGenerate ? Config : HostFactory.Config);
        if (!GlobalsOrErr)
          return fail(GlobalsOrErr.error().message());
        Globals = std::move(GlobalsOrErr.value());
      }
      // A slot per thread for each by-value argument, which takes its writes.
      // An image whose entry function takes nothing by value has no table.
      uint64_t SlotBytes = 0;
      if (auto SlotsOrErr = readSymbol(Program, Device, ByValSlotsName)) {
        auto BytesOrErr = inputgen_gpu::byValSlotBytes(SlotsOrErr.value());
        if (!BytesOrErr)
          return fail(BytesOrErr.error().message());
        SlotBytes = BytesOrErr.value();
      }
      if (IsGenerate) {
        // Objects grow in the launch, and a pool smaller than the largest that
        // runs out does not run again, so the first pool is by default the
        // largest. Without --pool-bytes it is the most the factory may take,
        // its other parts counted, clamped to an explicit --max-pool-bytes;
        // without --max-pool-bytes the largest pool is the same, or at least
        // the pool an option set.
        if (!Config.PoolBytes || !Config.MaxPoolBytes) {
          uint64_t Default = inputgen_gpu::defaultPoolBytes(
              Config, Globals, SlotBytes, DeviceBytes);
          if (!Default && !Config.MaxPoolBytes)
            return fail("the factory's parts other than its pool take more "
                        "than the default allocation; set --pool-bytes");
          if (!Config.PoolBytes)
            Config.PoolBytes = !Config.MaxPoolBytes ? Default
                               : Default ? std::min(Default, Config.MaxPoolBytes)
                                         : Config.MaxPoolBytes;
          if (!Config.MaxPoolBytes)
            Config.MaxPoolBytes = std::max(Default, Config.PoolBytes);
        }
        auto FactoryOrErr =
            inputgen_gpu::createGenerationFactory(Config, std::move(Globals));
        if (!FactoryOrErr)
          return fail(FactoryOrErr.error().message());
        HostFactory = std::move(FactoryOrErr).value();
      } else if (std::optional<std::string> Difference =
                     compareInputGlobals(HostFactory.Globals, Globals)) {
        return fail(*Difference);
      }
      if (inputgen_gpu::Error Failure =
              inputgen_gpu::addByValSlots(HostFactory, SlotBytes))
        return fail(Failure.message());
    }

    // Zero the factory on the device, then copy what the host wrote of it: the
    // pool's untouched bytes and the by-value slots never cross the bus.
    void *DeviceFactory;
    if (ol_result_t Result = olMemAlloc(Context, Device, OL_ALLOC_TYPE_DEVICE,
                                        HostFactory.size(), &DeviceFactory))
      return fail("failed to allocate the factory on the device", Result);
    const uint32_t Zero = 0;
    if (ol_result_t Result = olMemFill(Queue, DeviceFactory, sizeof(Zero),
                                       &Zero, HostFactory.size()))
      return fail("failed to zero the factory on the device", Result);
    if (ol_result_t Result = olSyncQueue(Queue))
      return fail("failed to zero the factory on the device", Result);
    uint64_t CopiedTo = 0, CopiedFrom = 0;
    for (const inputgen_gpu::FactoryRange &Range :
         inputgen_gpu::uploadRanges(HostFactory)) {
      if (!Range.Bytes)
        continue;
      if (ol_result_t Result = olMemcpy(
              /*Queue=*/nullptr, static_cast<char *>(DeviceFactory) + Range.Offset,
              Device, HostFactory.data() + Range.Offset,
              /*SrcDevice=*/nullptr, Range.Bytes))
        return fail("failed to copy factory to device", Result);
      CopiedTo += Range.Bytes;
    }
    // Read these parts of the device's factory into the host's.
    auto CopyBack = [&](ArrayRef<inputgen_gpu::FactoryRange> Ranges)
        -> ol_result_t {
      for (const inputgen_gpu::FactoryRange &Range : Ranges) {
        if (!Range.Bytes)
          continue;
        if (ol_result_t Result = olMemcpy(
                /*Queue=*/nullptr, HostFactory.data() + Range.Offset,
                /*DstDevice=*/nullptr,
                static_cast<char *>(DeviceFactory) + Range.Offset, Device,
                Range.Bytes))
          return Result;
        CopiedFrom += Range.Bytes;
      }
      return nullptr;
    };

    // Launch the kernels in order. Each launch returns when the kernel has
    // finished, so the replay image's program starts after every write of its
    // setup kernel. Each element of Args points to an argument's value, so pass
    // the address of this host variable, which holds the device allocation.
    const inputgen_gpu::FactoryConfig &Launch = HostFactory.Config;
    ol_kernel_launch_size_args_t LaunchSize{};
    LaunchSize.Dimensions = 3;
    LaunchSize.NumGroups = {Launch.NumTeamsX, Launch.NumTeamsY, Launch.NumTeamsZ};
    LaunchSize.GroupSize = {Launch.NumThreadsX, Launch.NumThreadsY,
                            Launch.NumThreadsZ};
    void *Args[] = {&DeviceFactory};
    size_t ArgSizes[] = {sizeof(DeviceFactory)};
    // Launch a kernel and wait for it; with --time-kernels, give its GPU time.
    auto LaunchKernel = [&](size_t Index, float &Milliseconds) -> int {
      auto LaunchFailed = [&](ol_result_t Result) {
        return fail("failed to launch kernel '" + KernelNames[Index] + "'",
                    Result);
      };
      // To time it, the launch goes on the queue between two profiling events;
      // without the queue, the call returns when the kernel has finished.
      ol_event_handle_t Start, End;
      if (TimeKernelsOpt)
        if (ol_result_t Result =
                olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &Start))
          return fail("failed to record an event", Result);
      if (ol_result_t Result = olLaunchKernel(
              TimeKernelsOpt ? Queue : nullptr, Device, Kernels[Index],
              &LaunchSize, /*Properties=*/nullptr, 1, Args, ArgSizes))
        return LaunchFailed(Result);
      if (!TimeKernelsOpt)
        return 0;
      // A fault in the kernel shows when the queue is waited for, or already
      // when the end event is recorded: then the wait for the queue tells a
      // fault from a failure to record.
      ol_result_t Recorded =
          olCreateEvent(Queue, OL_EVENT_FLAGS_ENABLE_PROFILING, &End);
      if (ol_result_t Result = Recorded ? olSyncQueue(Queue) : olSyncEvent(End))
        return LaunchFailed(Result);
      if (Recorded)
        return fail("failed to record an event", Recorded);
      if (ol_result_t Result = olGetEventElapsedTime(Start, End, &Milliseconds))
        return fail("failed to time kernel '" + KernelNames[Index] + "'",
                    Result);
      for (ol_event_handle_t Event : {Start, End})
        if (ol_result_t Result = olDestroyEvent(Event))
          return fail("failed to destroy an event", Result);
      return 0;
    };
    // With --time-kernels, print a launch's GPU time, whether its run is a
    // relaunch, and whether it ran out of memory and generation runs again.
    auto PrintTime = [&](size_t Index, float Milliseconds,
                         StringRef OutOfMemory, bool Relaunching) {
      if (!TimeKernelsOpt)
        return;
      // Escaped, so that the name cannot break the line.
      errs() << "llvm-inputgen-gpu: kernel '" << KernelNames[Index] << "' of '";
      errs().write_escaped(EntryName);
      errs() << "' took " << format("%.3f", Milliseconds) << " ms";
      SmallVector<std::string, 2> Notes;
      if (Relaunches)
        Notes.push_back(
            ("relaunch " + Twine(Relaunches) + ": " + RelaunchReason).str());
      if (!OutOfMemory.empty())
        Notes.push_back(("out of memory: " + OutOfMemory +
                         (Relaunching ? "; relaunching" : ""))
                            .str());
      if (!Notes.empty())
        errs() << " (" << join(Notes, "; ") << ")";
      errs() << "\n";
    };
    // The setup kernel checks the image's input globals and gives their
    // addresses; write each one's bytes before the program runs. A generate
    // image without input globals has no setup kernel, and nothing to write.
    if (Kernels[0]) {
      float Milliseconds = 0;
      if (int Status = LaunchKernel(0, Milliseconds))
        return Status;
      PrintTime(0, Milliseconds, /*OutOfMemory=*/"", /*Relaunching=*/false);
      if (ol_result_t Result =
              CopyBack(inputgen_gpu::globalSetupRanges(HostFactory)))
        return fail("failed to copy factory from device", Result);
      auto AddressesOrErr = inputgen_gpu::inspectGlobalSetup(HostFactory);
      if (!AddressesOrErr)
        return fail("image '" + ImageFilename + "' does not match the record: " +
                    AddressesOrErr.error().message());
      if (int Status = writeInputGlobals(Program, Device, HostFactory.Globals,
                                         AddressesOrErr.value()))
        return Status;
    }

    // The program's line waits for the run's first error, which says whether
    // it ran out of memory.
    float Milliseconds = 0;
    if (int Status = LaunchKernel(1, Milliseconds))
      return Status;
    // The fixed part first: it holds the launch's error, which decides
    // whether generation runs again, and how much of the pool is used.
    ol_result_t Copied = CopyBack(inputgen_gpu::fixedRange(HostFactory));
    if (Copied) {
      PrintTime(1, Milliseconds, /*OutOfMemory=*/"", /*Relaunching=*/false);
      return fail("failed to copy factory from device", Copied);
    }

    // Objects grow in the launch, so generation runs again only when the
    // largest pool ran out, or an access across two pieces apart in the pool
    // needs objects whose first piece holds it (inputgen_gpu::retryConfig):
    // with the largest pool and first pieces sized for the objects needed so
    // far, while that gets further. Its sizing reads only the fixed part.
    const inputgen_gpu::FactoryConfig &Ran = HostFactory.Config;
    uint32_t Code = inputgen_gpu::inspectLaunchError(HostFactory).Code;
    StringRef OutOfMemory;
    if (Code == inputgen_gpu::PoolErrorCode)
      OutOfMemory = "the pool ran out";
    else if (Code == inputgen_gpu::ObjectErrorCode)
      OutOfMemory = "an access across pieces";
    std::optional<inputgen_gpu::FactoryConfig> Next;
    if (IsGenerate && !OutOfMemory.empty())
      Next = inputgen_gpu::retryConfig(HostFactory, Needs);
    // The pool's used part only for a run that does not run again.
    if (!Next) {
      Copied = CopyBack(inputgen_gpu::usedPoolRanges(HostFactory));
      if (Copied) {
        PrintTime(1, Milliseconds, OutOfMemory, /*Relaunching=*/false);
        return fail("failed to copy factory from device", Copied);
      }
    }
    if (ReportMemoryOpt)
      errs() << "llvm-inputgen-gpu: factory of " << HostFactory.size()
             << " bytes, pool of " << HostFactory.Config.PoolBytes
             << " bytes; copied " << CopiedTo << " bytes to the device and "
             << CopiedFrom << " bytes from it\n";
    PrintTime(1, Milliseconds, OutOfMemory, /*Relaunching=*/Next.has_value());
    if (!Next)
      break;
    if (Code == inputgen_gpu::PoolErrorCode)
      errs() << "llvm-inputgen-gpu: the pool of " << Ran.PoolBytes
             << " bytes ran out";
    else
      errs() << "llvm-inputgen-gpu: an access across two pieces needs objects "
                "of "
             << inputgen_gpu::neededObjectBytes(HostFactory) << " bytes";
    errs() << "; generating again with objects of " << Next->ObjectBytes
           << " bytes in a pool of " << Next->PoolBytes << " bytes\n";
    Config = *Next;
    ++Relaunches;
    RelaunchReason = OutOfMemory;
    if (ol_result_t Result = olMemFree(Context, DeviceFactory))
      return fail("failed to free the factory on the device", Result);
    if (ol_result_t Result = olDestroyProgram(Program))
      return fail("failed to unload image '" + ImageFilename + "'", Result);
  }
  // A launch's error is the first one any thread reported; every thread
  // stopped at its next check after it, so none of their results count.
  inputgen_gpu::LaunchError Failure =
      inputgen_gpu::inspectLaunchError(HostFactory);
  // A pool smaller than the largest is the one asked for, and does not run
  // again.
  if (IsGenerate && Failure.Code == inputgen_gpu::PoolErrorCode &&
      HostFactory.Config.PoolBytes < HostFactory.Config.MaxPoolBytes)
    return fail("device GPU thread " + Twine(Failure.Thread) +
                " reported InputGen factory error " + Twine(Failure.Code) +
                ": the objects need more than the pool, " +
                Twine(HostFactory.Config.PoolBytes) +
                " bytes; raise --pool-bytes");
  if (IsGenerate && (Failure.Code == inputgen_gpu::PoolErrorCode ||
                     Failure.Code == inputgen_gpu::ObjectErrorCode))
    return fail("device GPU thread " + Twine(Failure.Thread) +
                " reported InputGen factory error " + Twine(Failure.Code) +
                ": the objects need more than the largest pool, " +
                Twine(HostFactory.Config.MaxPoolBytes) +
                " bytes; raise --max-pool-bytes");
  if (Failure.Code)
    return fail("device GPU thread " + Twine(Failure.Thread) +
                " reported InputGen factory error " + Twine(Failure.Code));

  if (IsGenerate) {
    if (inputgen_gpu::Error Failure = inputgen_gpu::writeGenerationRecord(
            DataFilename.str().str(), HostFactory))
      return fail(Failure.message());
    outs() << "serialized input = " << DataFilename << "\n";
  }

  auto Results = inputgen_gpu::inspectThreadResults(HostFactory);
  if (!Results)
    return fail(Results.error().message());
  for (size_t Thread = 0; Thread < Results.value().size(); ++Thread) {
    const inputgen_gpu::ThreadResult &Result = Results.value()[Thread];
    if (Result.ErrorCode)
      return fail("device GPU thread " + Twine(Thread) +
                  " reported InputGen factory error " +
                  Twine(Result.ErrorCode));
    if (Result.Kind == inputgen_gpu::ResultKind::None)
      continue;
    outs() << (IsGenerate ? "result" : "replay result") << "[" << Thread
           << "] = ";
    // Each floating-point format is the shortest that reads back exactly.
    if (Result.Kind == inputgen_gpu::ResultKind::Float)
      outs() << format("%.9g", bit_cast<float>(uint32_t(Result.ResultBits[0])));
    else if (Result.Kind == inputgen_gpu::ResultKind::Double)
      outs() << format("%.17g", bit_cast<double>(Result.ResultBits[0]));
    else if (Result.Kind == inputgen_gpu::ResultKind::Half)
      // A half converts to float exactly, and five digits read back to it.
      outs() << format("%.5g", APFloat(APFloat::IEEEhalf(),
                                       APInt(16, Result.ResultBits[0]))
                                   .convertToFloat());
    else if (Result.Kind == inputgen_gpu::ResultKind::Integer128)
      outs() << toString(APInt(128, {Result.ResultBits[0], Result.ResultBits[1]}),
                         10, /*Signed=*/true);
    else
      outs() << int64_t(Result.ResultBits[0]);
    outs() << "\n";
  }
  // What the kernel left in each object, for comparing the modes of one
  // record; a generation's objects come from the table the run filled.
  if (IsGenerate) {
    auto Layout = inputgen_gpu::describeObjects(HostFactory);
    if (!Layout)
      return fail(Layout.error().message());
    Objects = std::move(Layout).value();
  }
  for (const inputgen_gpu::ObjectDigest &Object :
       inputgen_gpu::objectDigests(HostFactory, *Objects))
    outs() << "object " << Object.Path << " = "
           << format_hex(Object.Digest, 18) << "\n";
  return 0;
}

} // namespace

int main(int Argc, char **Argv) {
  cl::ParseCommandLineOptions(
      Argc, Argv,
      "Launch an InputGen GPU kernel from a device image\n\n"
      "  generate <image>        fabricate the input of the generate image's\n"
      "                          program and record it\n"
      "  replay <image>          run the replay image, the program's own "
      "code,\n"
      "                          on a record\n"
      "  replay-checked <image>  replay a record with the generate image, "
      "which\n"
      "                          checks every access\n\n"
      "The record is the image's name with its extension replaced by\n"
      "'inputgen', unless --inputgen-data names it.\n");
  return runInputGenGPU();
}
