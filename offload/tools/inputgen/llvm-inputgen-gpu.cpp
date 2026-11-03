//===- llvm-inputgen-gpu.cpp - Launch InputGen GPU entry kernels ----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Launch a prebuilt direct-entry InputGen GPU image through libomptarget.
// compiler-rt's host codec owns the factory and input-record representations;
// this tool owns command-line policy, device-image registration, and launch.
//
//===----------------------------------------------------------------------===//

#include "omptarget.h"

#include "inputgen_gpu/InputGenGPUCodec.h"

#include "llvm/ADT/ScopeExit.h"
#include "llvm/Frontend/Offloading/Utility.h"
#include "llvm/Frontend/OpenMP/OMPConstants.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/Path.h"
#include "llvm/Support/WithColor.h"
#include "llvm/Support/raw_ostream.h"

#include <algorithm>
#include <cstdint>
#include <string>

using namespace llvm;

namespace {

constexpr StringLiteral InputGenGPUEntryPointName = "__ig_entry";
constexpr int32_t DeviceId = 0;

cl::opt<std::string> ModeArg(cl::Positional, cl::desc("<generate|replay>"),
                             cl::Required);
cl::opt<std::string> ImageFilename(cl::Positional, cl::desc("<image>"),
                                   cl::Required);
cl::opt<std::string>
    InputGenDataFilename("inputgen-data",
                         cl::desc("File to write generated input to, or read "
                                  "replay input from"));

// Replay uses the geometry and capacity that were recorded.
cl::opt<uint32_t> NumTeamsOpt("num-teams",
                              cl::desc("Teams to launch when generating"));
cl::opt<uint32_t> NumThreadsOpt("num-threads",
                                cl::desc("Threads per team when generating"));
cl::opt<uint64_t> ObjectBytesOpt("object-bytes",
                                 cl::desc("Capacity of each object"),
                                 cl::init(1024));
cl::opt<uint32_t> ObjectsPerThreadOpt(
    "objects-per-thread",
    cl::desc("Objects per GPU thread, including the argument object"),
    cl::init(4));

// Report a failure, and give the tool's exit code.
int fail(const Twine &Message) {
  WithColor::error(errs(), "llvm-inputgen-gpu") << Message << "\n";
  return 1;
}

int runInputGenGPU() {
  if (ModeArg != "generate" && ModeArg != "replay")
    return fail("invalid mode '" + ModeArg +
                "'; expected 'generate' or 'replay'");
  bool IsGenerate = ModeArg == "generate";

  SmallString<256> DataFilename(InputGenDataFilename);
  if (DataFilename.empty()) {
    DataFilename = ImageFilename;
    sys::path::replace_extension(DataFilename, "inputgen");
  }

  // Create the factory: from the options, or from the recording for replay.
  auto FactoryOrErr =
      IsGenerate ? inputgen_gpu::createGenerationFactory(
                       {std::max(NumTeamsOpt.getValue(), 1u),
                        std::max(NumThreadsOpt.getValue(), 1u), ObjectBytesOpt,
                        ObjectsPerThreadOpt})
                 : inputgen_gpu::createReplayFactory(DataFilename.str().str());
  if (!FactoryOrErr)
    return fail(FactoryOrErr.error().message());
  inputgen_gpu::Factory HostFactory = std::move(FactoryOrErr).value();

  // Register the image, whose only entry is the kernel.
  auto ImageBuffer = MemoryBuffer::getFile(ImageFilename, /*IsText=*/false,
                                           /*RequiresNullTerminator=*/false);
  if (!ImageBuffer)
    return fail("failed to read image file '" + ImageFilename + "'");
  llvm::offloading::EntryTy Entry{0x0, 0x1,     object::OffloadKind::OFK_OpenMP,
                                  0,   nullptr, nullptr,
                                  0,   0,       nullptr};
  Entry.SymbolName = const_cast<char *>(InputGenGPUEntryPointName.data());
  Entry.Address = reinterpret_cast<void *>(0x1);
  __tgt_device_image DeviceImage;
  DeviceImage.ImageStart = const_cast<char *>((*ImageBuffer)->getBufferStart());
  DeviceImage.ImageEnd = const_cast<char *>((*ImageBuffer)->getBufferEnd());
  DeviceImage.EntriesBegin = &Entry;
  DeviceImage.EntriesEnd = &Entry + 1;
  __tgt_bin_desc Desc;
  Desc.NumDeviceImages = 1;
  Desc.DeviceImages = &DeviceImage;
  Desc.HostEntriesBegin = &Entry;
  Desc.HostEntriesEnd = &Entry + 1;
  __tgt_register_lib(&Desc);

  if (omp_get_num_devices() <= 0)
    return fail("no OpenMP target devices are available");

  // Copy the factory to the device.
  int HostDevice = omp_get_initial_device();
  void *DeviceFactory = omp_target_alloc(HostFactory.size(), DeviceId);
  if (!DeviceFactory)
    return fail("omp_target_alloc failed on device " + Twine(DeviceId));
  scope_exit FreeDeviceFactory(
      [&] { omp_target_free(DeviceFactory, DeviceId); });
  if (omp_target_memcpy(DeviceFactory, HostFactory.data(), HostFactory.size(),
                        0, 0, DeviceId, HostDevice) != 0)
    return fail("failed to copy factory to device");

  // Launch the kernel. A literal target parameter is forwarded verbatim by
  // libomptarget, so pass the device allocation's value, not the address of
  // this host variable, which the GPU would dereference. libomptarget fills the
  // second slot with the OpenMP ABI's dyn_ptr, which __ig_entry never
  // dereferences.
  void *ArgBasePtrs[2] = {DeviceFactory, nullptr};
  void *ArgPtrs[2] = {DeviceFactory, nullptr};
  int64_t ArgSizes[2] = {sizeof(DeviceFactory), sizeof(void *)};
  int64_t ArgTypes[2] = {OMP_TGT_MAPTYPE_TARGET_PARAM | OMP_TGT_MAPTYPE_LITERAL,
                         OMP_TGT_MAPTYPE_TARGET_PARAM |
                             OMP_TGT_MAPTYPE_LITERAL};
  const inputgen_gpu::FactoryConfig &Config = HostFactory.Config;
  KernelArgsTy KernelArgs{};
  KernelArgs.Version = OMP_KERNEL_ARG_VERSION;
  KernelArgs.NumArgs = 2;
  KernelArgs.ArgBasePtrs = ArgBasePtrs;
  KernelArgs.ArgPtrs = ArgPtrs;
  KernelArgs.ArgSizes = ArgSizes;
  KernelArgs.ArgTypes = ArgTypes;
  KernelArgs.Flags.StrictBlocks = 1;
  KernelArgs.Flags.StrictThreads = 1;
  KernelArgs.UserNumBlocks[0] = Config.NumTeams;
  KernelArgs.UserNumBlocks[1] = 1;
  KernelArgs.UserNumBlocks[2] = 1;
  KernelArgs.UserThreadLimit[0] = Config.NumThreads;
  KernelArgs.UserThreadLimit[1] = 1;
  KernelArgs.UserThreadLimit[2] = 1;
  if (__tgt_target_kernel(nullptr, DeviceId, Config.NumTeams, Config.NumThreads,
                          Entry.Address, &KernelArgs) != OMP_TGT_SUCCESS)
    return fail("failed to launch entry kernel '" + InputGenGPUEntryPointName +
                "'");

  if (omp_target_memcpy(HostFactory.data(), DeviceFactory, HostFactory.size(),
                        0, 0, HostDevice, DeviceId) != 0)
    return fail("failed to copy factory from device");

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
    if (Result.ResultSize)
      outs() << (IsGenerate ? "result" : "replay result") << "[" << Thread
             << "] = " << Result.ResultBits << "\n";
  }
  return 0;
}

} // namespace

int main(int Argc, char **Argv) {
  cl::ParseCommandLineOptions(
      Argc, Argv, "Launch an InputGen GPU entry kernel from a device image\n");
  return runInputGenGPU();
}
