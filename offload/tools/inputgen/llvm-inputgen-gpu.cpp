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

// The generate image's kernel, and the replay image's two: the first puts the
// recorded pointers in place, the second runs the program.
constexpr StringLiteral InputGenGPUEntryPointName = "__ig_entry";
constexpr StringLiteral ReplaySetupName = "__ig_replay_setup";
constexpr StringLiteral ReplayEntryPointName = "__ig_replay_entry";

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
cl::opt<uint64_t> ObjectBytesOpt("object-bytes",
                                 cl::desc("Capacity of each object, a multiple of 16"),
                                 cl::init(1024));
cl::opt<uint32_t> ObjectsPerThreadOpt(
    "objects-per-thread",
    cl::desc("Objects per GPU thread, including the argument object"),
    cl::init(4));
cl::opt<uint64_t>
    SeedOpt("seed",
            cl::desc("Seed of generated values; GPU thread I uses seed + I"),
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
  Config.ObjectsPerThread = ObjectsPerThreadOpt;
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

  // Create the factory: from the options, or from the recording for replay,
  // which ignores the options, so they need not even parse.
  inputgen_gpu::FactoryConfig Config;
  if (IsGenerate)
    if (std::optional<std::string> Error = readGenerationConfig(Config))
      return fail(*Error);
  auto FactoryOrErr =
      IsGenerate ? inputgen_gpu::createGenerationFactory(Config)
                 : inputgen_gpu::createReplayFactory(DataFilename.str().str());
  if (!FactoryOrErr)
    return fail(FactoryOrErr.error().message());
  inputgen_gpu::Factory HostFactory = std::move(FactoryOrErr).value();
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
    KernelNames = {InputGenGPUEntryPointName};
  SmallVector<ol_symbol_handle_t, 2> Kernels;
  for (StringLiteral Name : KernelNames) {
    ol_symbol_handle_t Kernel;
    ol_result_t Result =
        olGetSymbol(Program, Name.data(), OL_SYMBOL_KIND_KERNEL, &Kernel);
    if (!Result) {
      Kernels.push_back(Kernel);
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

  // Copy the factory to the device.
  void *DeviceFactory;
  if (ol_result_t Result = olMemAlloc(Context, Device, OL_ALLOC_TYPE_DEVICE,
                                      HostFactory.size(), &DeviceFactory))
    return fail("failed to allocate the factory on the device", Result);
  if (ol_result_t Result =
          olMemcpy(/*Queue=*/nullptr, DeviceFactory, Device, HostFactory.data(),
                   /*SrcDevice=*/nullptr, HostFactory.size()))
    return fail("failed to copy factory to device", Result);

  // Launch the kernels in order. Without a queue the call returns when the
  // kernel has finished, so the replay image's program starts after every
  // write of its setup kernel. Each element of Args points to an argument's
  // value, so pass the address of this host variable, which holds the device
  // allocation.
  const inputgen_gpu::FactoryConfig &Launch = HostFactory.Config;
  ol_kernel_launch_size_args_t LaunchSize{};
  LaunchSize.Dimensions = 3;
  LaunchSize.NumGroups = {Launch.NumTeamsX, Launch.NumTeamsY, Launch.NumTeamsZ};
  LaunchSize.GroupSize = {Launch.NumThreadsX, Launch.NumThreadsY,
                          Launch.NumThreadsZ};
  void *Args[] = {&DeviceFactory};
  size_t ArgSizes[] = {sizeof(DeviceFactory)};
  for (auto [Kernel, Name] : zip(Kernels, KernelNames))
    if (ol_result_t Result =
            olLaunchKernel(/*Queue=*/nullptr, Device, Kernel, &LaunchSize,
                           /*Properties=*/nullptr, 1, Args, ArgSizes))
      return fail("failed to launch kernel '" + Name + "'", Result);

  if (ol_result_t Result =
          olMemcpy(/*Queue=*/nullptr, HostFactory.data(), /*DstDevice=*/nullptr,
                   DeviceFactory, Device, HostFactory.size()))
    return fail("failed to copy factory from device", Result);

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
