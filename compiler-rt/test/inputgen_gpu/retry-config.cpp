// The sizes a generation runs again with after error 8 or 9: the largest pool,
// and objects that leave room for twice the objects needed so far (at least
// 16) but hold every object needed so far and the arguments; after error 8
// with a smaller pool only the pool grows, and after error 8 with the largest
// pool the objects shrink. No configuration when nothing within the largest
// pool gets further. A simulated kernel shows a sequence of runs ending in
// success, and one ending in a refusal.
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"

#include <cassert>
#include <cstdint>

using namespace inputgen_gpu;

static FactoryConfig config(uint64_t ObjectBytes, uint64_t PoolBytes,
                            uint64_t MaxPoolBytes) {
  FactoryConfig Config;
  Config.ObjectBytes = ObjectBytes;
  Config.PoolBytes = PoolBytes;
  Config.MaxPoolBytes = MaxPoolBytes;
  return Config;
}

// A kernel that creates Objects - 1 objects after the arguments, one after
// another, and writes Bytes of each: the first error a run of it reports, as
// the device would, with the objects it created. Object k starts at
// k * ObjectBytes, object 0 reserving ObjectBytes.
struct Run {
  uint32_t Code = 0;
  uint32_t ObjectCount = 1;
};
static Run simulate(const FactoryConfig &Config, uint32_t Objects,
                    uint64_t Bytes) {
  Run R;
  for (uint32_t I = 1; I < Objects; ++I) {
    if ((uint64_t(R.ObjectCount) + 1) * Config.ObjectBytes > Config.PoolBytes) {
      R.Code = PoolErrorCode;
      return R;
    }
    ++R.ObjectCount;
    if (Bytes > Config.ObjectBytes) {
      R.Code = ObjectErrorCode;
      return R;
    }
  }
  return R;
}

// Generate until a run succeeds or no configuration is left; the runs taken,
// and whether the last succeeded.
static int generate(FactoryConfig Config, uint32_t Objects, uint64_t Bytes,
                    bool &Succeeded) {
  MemoryNeeds Needs;
  for (int Runs = 1; Runs < 100; ++Runs) {
    Run R = simulate(Config, Objects, Bytes);
    if (!R.Code) {
      Succeeded = true;
      return Runs;
    }
    std::optional<FactoryConfig> Next =
        retryConfig(Config, R.Code, R.ObjectCount, 16,
                    R.Code == ObjectErrorCode ? Bytes : 0, Needs);
    if (!Next) {
      Succeeded = false;
      return Runs;
    }
    Config = *Next;
  }
  assert(false && "the runs did not end");
  return 0;
}

int main() {
  const uint64_t MiB500 = 500ull << 20;

  // Error 9 from the defaults, with 3 objects: the largest pool shared out
  // among 16 objects.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 16384, MiB500), ObjectErrorCode, 3, 24, 1072, Needs);
    assert(Next && Next->ObjectBytes == 32768000 && Next->PoolBytes == MiB500);
    assert(Needs.ObjectBytes == 1072 && Needs.Objects == 3);
    // Everything else is kept.
    assert(Next->MaxPoolBytes == MiB500 && Next->MaxObjects == 1024);
  }
  // With 100 objects, 200 shares: 2621440 bytes.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 16384, MiB500), ObjectErrorCode, 100, 24, 1100, Needs);
    assert(Next && Next->ObjectBytes == 2621440 && Next->PoolBytes == MiB500);
  }
  // The end needed wins over the share, rounded up to 16.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 16384, 65536), ObjectErrorCode, 3, 24, 7999, Needs);
    assert(Next && Next->ObjectBytes == 8000 && Next->PoolBytes == 65536);
  }
  // Error 8 with a smaller pool: only the pool grows.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 16384, MiB500), PoolErrorCode, 16, 24, 0, Needs);
    assert(Next && Next->ObjectBytes == 1024 && Next->PoolBytes == MiB500);
    assert(Needs.Objects == 17);
  }
  // Error 8 with the largest pool: the objects shrink to 34 shares, but no
  // smaller than the arguments.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(4096, 65536, 65536), PoolErrorCode, 16, 24, 0, Needs);
    assert(Next && Next->ObjectBytes == 1920 && Next->PoolBytes == 65536);
    Needs = MemoryNeeds();
    Next = retryConfig(config(4096, 65536, 65536), PoolErrorCode, 16, 3000, 0,
                       Needs);
    assert(Next && Next->ObjectBytes == 3008);
  }
  // Error 8 with a smaller pool that, at the largest, holds no more objects
  // (8 of 4096 bytes in 32784): the objects shrink at once.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next =
        retryConfig(config(4096, 32768, 32784), PoolErrorCode, 8, 24, 0, Needs);
    assert(Next && Next->ObjectBytes == 1808 && Next->PoolBytes == 32784);
  }
  // Error 9 after error 8 shrank the objects: the share is for twice the most
  // objects any run needed (9, so 18 shares of 3632 bytes), and the objects
  // hold the 3800 bytes needed.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next =
        retryConfig(config(8192, 65536, 65536), PoolErrorCode, 8, 24, 0, Needs);
    assert(Next && Next->ObjectBytes == 3632);
    Next = retryConfig(*Next, ObjectErrorCode, 2, 24, 3800, Needs);
    assert(Next && Next->ObjectBytes == 3808 && Next->PoolBytes == 65536);
    assert(65536 / Next->ObjectBytes >= Needs.Objects);
  }
  // Error 8 with the largest pool, where no smaller objects hold what a run
  // needed: none.
  {
    MemoryNeeds Needs;
    Needs.ObjectBytes = 1072;
    assert(!retryConfig(config(1024, 16384, 16384), PoolErrorCode, 16, 24, 0,
                        Needs));
  }
  // Error 9 past the largest object, or with objects that leave no room for
  // those already needed: none. Arguments not yet set (UINT64_MAX) count as
  // none.
  {
    MemoryNeeds Needs;
    assert(!retryConfig(config(1024, 4096, 4096), ObjectErrorCode, 2, 24, 5000,
                        Needs));
    Needs = MemoryNeeds();
    assert(!retryConfig(config(1024, 4096, 4096), ObjectErrorCode, 4, 24, 1232,
                        Needs));
    Needs = MemoryNeeds();
    std::optional<FactoryConfig> Next =
        retryConfig(config(1024, 16384, MiB500), ObjectErrorCode, 3, UINT64_MAX,
                    1072, Needs);
    assert(Next && Next->ObjectBytes == 32768000);
  }
  // Errors other than 8 and 9 never run again.
  {
    MemoryNeeds Needs;
    assert(!retryConfig(config(1024, 16384, MiB500), 3, 3, 24, 0, Needs));
    assert(!retryConfig(config(1024, 16384, MiB500), 2, 3, 24, 0, Needs));
  }

  bool Succeeded = false;
  // An elementwise kernel: 4 objects of 1 MiB each, one rerun.
  assert(generate(config(1024, 16384, MiB500), 4, 1 << 20, Succeeded) == 2 &&
         Succeeded);
  // 40 objects of 20000 bytes in 1 MiB: error 9, then error 8 twice as the
  // objects shrink, then success.
  assert(generate(config(1024, 16384, 1 << 20), 40, 20000, Succeeded) == 4 &&
         Succeeded);
  // 60 of them do not fit: the runs end in a refusal.
  assert(generate(config(1024, 16384, 1 << 20), 60, 20000, Succeeded) == 4 &&
         !Succeeded);
  // Many small objects: the pool grows once, to the largest.
  assert(generate(config(1024, 16384, MiB500), 500, 512, Succeeded) == 2 &&
         Succeeded);
  return 0;
}
