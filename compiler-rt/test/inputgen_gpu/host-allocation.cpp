// The host's copy of a generation factory has the device factory's size. Its
// untouched pages take no memory (calloc), but it needs that much address
// space: under an address-space limit below it, creating the factory, or
// adding by-value slots to it, is an error that names --pool-bytes rather
// than an uncaught allocation failure (review F4). Linux only: the limit is
// RLIMIT_AS, set a little above what the process already maps.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>

#ifdef __linux__
#include <sys/resource.h>
#include <unistd.h>
#endif

using namespace inputgen_gpu;

int main() {
#ifdef __linux__
  // What the process maps now, from /proc/self/statm, in bytes.
  unsigned long Pages = 0;
  FILE *Statm = std::fopen("/proc/self/statm", "r");
  assert(Statm && std::fscanf(Statm, "%lu", &Pages) == 1);
  std::fclose(Statm);
  const uint64_t MiB = uint64_t(1) << 20;
  uint64_t Mapped = uint64_t(Pages) * uint64_t(sysconf(_SC_PAGESIZE));

  // A factory of three 64 MiB regions fits a limit 512 MiB above that; one of
  // three 1 GiB regions does not.
  rlimit Limit = {Mapped + 512 * MiB, Mapped + 512 * MiB};
  assert(!setrlimit(RLIMIT_AS, &Limit));
  FactoryConfig Small{1, 1, 1024, 16, /*Seed=*/0};
  Small.PoolBytes = Small.MaxPoolBytes = 64 * MiB;
  auto Fits = createGenerationFactory(Small, {});
  assert(Fits);

  FactoryConfig Large = Small;
  Large.PoolBytes = Large.MaxPoolBytes = 1024 * MiB;
  auto Failed = createGenerationFactory(Large, {});
  assert(!Failed);
  const std::string &Message = Failed.error().message();
  assert(Message.find("could not allocate") != std::string::npos &&
         Message.find("--pool-bytes") != std::string::npos);

  // By-value slots that would take the factory past the limit.
  Factory F = std::move(Fits).value();
  Error Slots = addByValSlots(F, 512 * MiB);
  assert(Slots && Slots.message().find("could not allocate") !=
                      std::string::npos);
#endif
  return 0;
}
