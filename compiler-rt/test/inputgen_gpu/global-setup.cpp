// __ig_setup_globals, as both images' setup kernels call it, run by GPU thread
// 0 alone: the image's input globals must be the factory's, each by name hash
// and size, in any order; then each one's address goes in the factory's table
// for the host to write, or none for one the host writes by name. Otherwise
// GlobalMismatch names the first factory global the image lacks, or one past
// them when the image has one more, and no address is given. A factory with
// globals starts unchecked, so an image without a setup is caught too.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static InputGlobal global(const std::string &Name, uint32_t AddressSpace,
                          size_t Size) {
  InputGlobal G;
  G.Name = Name;
  G.AddressSpace = AddressSpace;
  G.NameHash = inputgenGPUNameHash(Name.data(), Name.size());
  G.Bytes.assign(Size, 0x5a);
  return G;
}

static Factory factory() {
  FactoryConfig Config;
  Config.NumThreadsX = 2;
  Config.ObjectBytes = 64;
  Config.ObjectsPerThread = 1;
  auto F =
      createGenerationFactory(Config, {global("A", 1, 4), global("B", 4, 8)});
  assert(F);
  return std::move(F).value();
}

static InputGenGPUImageGlobal image(const std::string &Name, uint64_t Size,
                                    uint64_t Address) {
  return {inputgenGPUNameHash(Name.data(), Name.size()), Size, Address};
}

// The outcome of the setup run by GPU thread 0 over the given image.
static Result<std::vector<uint64_t>>
setup(Factory &F, const std::vector<InputGenGPUImageGlobal> &Image) {
  Thread = 0;
  __ig_setup_globals(F.data(), Image.data(), uint32_t(Image.size()));
  return inspectGlobalSetup(F);
}

static bool names(const Result<std::vector<uint64_t>> &R,
                  const std::string &Text) {
  return !R && R.error().message().find(Text) != std::string::npos;
}

int main() {
  // Only thread 0 does the work: another leaves the factory unchecked.
  Factory F = factory();
  std::vector<InputGenGPUImageGlobal> Both = {image("B", 8, 0),
                                              image("A", 4, 0x1000)};
  Thread = 1;
  __ig_setup_globals(F.data(), Both.data(), 2);
  assert(names(inspectGlobalSetup(F), "'A'"));

  // The image's globals in another order: each gets its address.
  auto Addresses = setup(F, Both);
  assert(Addresses && Addresses.value() == std::vector<uint64_t>({0x1000, 0}));

  // A missing global, one of another size, and one more in the image.
  F = factory();
  assert(names(setup(F, {image("A", 4, 0x1000)}), "'B' of 8 bytes"));
  F = factory();
  assert(names(setup(F, {image("A", 8, 0x1000), image("B", 8, 0)}),
               "'A' of 4 bytes"));
  F = factory();
  assert(names(setup(F, {image("A", 4, 0x1000), image("B", 8, 0),
                         image("C", 2, 0x2000)}),
               "the record does not hold"));
  // No address is given on a mismatch.
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  Header->GlobalMismatch = 0;
  Addresses = inspectGlobalSetup(F);
  assert(Addresses && Addresses.value() == std::vector<uint64_t>({0, 0}));

  // A factory without globals is checked by any image without them.
  FactoryConfig Config;
  Config.ObjectBytes = 64;
  auto None = createGenerationFactory(Config);
  assert(None);
  Factory Empty = std::move(None).value();
  Addresses = setup(Empty, {});
  assert(Addresses && Addresses.value().empty());
  // But not by one with globals.
  assert(
      names(setup(Empty, {image("A", 4, 0x1000)}), "the record does not hold"));
  return 0;
}
