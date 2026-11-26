// The sizes a generation runs again with, now that objects grow in the
// launch: only error 8 at the largest pool, for a known reason, and error 9,
// an access across two pieces apart in the pool. The next run takes the
// largest pool and gives every object a first piece that leaves room for twice
// the objects needed so far (at least 16) but holds every object needed so far
// and the arguments: smaller than the run's when a new object did not fit and
// nothing grew, larger otherwise. Error 8 below the largest pool, the one the
// user asked for, is final. No configuration when nothing within the largest
// pool gets further. A simulated kernel shows sequences of runs ending in
// success, and in a refusal.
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

static uint64_t align16(uint64_t Bytes) { return (Bytes + 15) & ~uint64_t(15); }

// A kernel that creates Objects - 1 objects after the arguments, one after
// another, and touches the end of Bytes of each, as the device runs it:
// object zero reserves ObjectBytes, each object takes a first piece of
// ObjectBytes from the pool's top and grows by pieces that double what it
// holds, the last clipped to what the pool has left when that holds the end.
// The first error a run reports, why the pool ran out, the objects it created
// and the largest end an object had to grow to.
struct Run {
  uint32_t Code = 0;
  uint32_t Failure = 0;
  uint32_t ObjectCount = 1;
  uint64_t Needed = 0;
};
static Run simulate(const FactoryConfig &Config, uint32_t Objects,
                    uint64_t Bytes) {
  Run R;
  uint64_t Top = Config.ObjectBytes, Pool = Config.PoolBytes;
  for (uint32_t I = 1; I < Objects; ++I) {
    if (Config.ObjectBytes > Pool - Top) {
      R.Code = PoolErrorCode;
      R.Failure = PoolCreation;
      return R;
    }
    Top += Config.ObjectBytes;
    ++R.ObjectCount;
    uint64_t Have = Config.ObjectBytes, Need = align16(Bytes);
    if (Need > Have && Need > R.Needed)
      R.Needed = Need;
    while (Have < Need) {
      uint64_t Piece = Have;
      if (Piece > Pool - Top)
        Piece = Pool - Top;
      if (Piece < Have && Have + Piece < Need) {
        R.Code = PoolErrorCode;
        R.Failure = PoolGrowth;
        return R;
      }
      Top += Piece;
      Have += Piece;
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
    std::optional<FactoryConfig> Next = retryConfig(
        Config, R.Code, R.ObjectCount, 16, R.Needed, R.Failure, Needs);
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
        config(1024, 16384, MiB500), ObjectErrorCode, 3, 24, 1072, 0, Needs);
    assert(Next && Next->ObjectBytes == 32768000 && Next->PoolBytes == MiB500);
    assert(Needs.ObjectBytes == 1072 && Needs.Objects == 3);
    // Everything else is kept.
    assert(Next->MaxPoolBytes == MiB500 && Next->MaxObjects == 1024);
  }
  // With 100 objects, 200 shares: 2621440 bytes.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 16384, MiB500), ObjectErrorCode, 100, 24, 1104, 0, Needs);
    assert(Next && Next->ObjectBytes == 2621440 && Next->PoolBytes == MiB500);
  }
  // The end needed wins over the share, rounded up to 16.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 16384, 65536), ObjectErrorCode, 3, 24, 7999, 0, Needs);
    assert(Next && Next->ObjectBytes == 8000 && Next->PoolBytes == 65536);
  }
  // Error 8 with a smaller pool, the one the user asked for, is final,
  // whatever ran out; so is error 8 at the largest pool for no known reason.
  {
    MemoryNeeds Needs;
    assert(!retryConfig(config(1024, 16384, MiB500), PoolErrorCode, 16, 24, 0,
                        PoolCreation, Needs));
    assert(!retryConfig(config(1024, 16384, MiB500), PoolErrorCode, 4, 24, 4096,
                        PoolGrowth, Needs));
    assert(!retryConfig(config(4096, 65536, 65536), PoolErrorCode, 16, 24, 0, 0,
                        Needs));
  }
  // Error 8 with the largest pool, when a new object did not fit and nothing
  // grew: the objects shrink to 34 shares, but no smaller than the arguments.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(4096, 65536, 65536), PoolErrorCode, 16, 24, 0, PoolCreation,
        Needs);
    assert(Next && Next->ObjectBytes == 1920 && Next->PoolBytes == 65536);
    Needs = MemoryNeeds();
    Next = retryConfig(config(4096, 65536, 65536), PoolErrorCode, 16, 3000, 0,
                       PoolCreation, Needs);
    assert(Next && Next->ObjectBytes == 3008);
  }
  // Error 8 with the largest pool when an object could not grow (review F17):
  // four 1280-byte objects in 6400 bytes. The first grew to 2048 and the
  // second to a clipped 1280, so the third could not grow; the next run gives
  // every object a first piece of the 1280 they needed.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 6400, 6400), PoolErrorCode, 4, 32, 1280, PoolGrowth, Needs);
    assert(Next && Next->ObjectBytes == 1280 && Next->PoolBytes == 6400);
    assert(Needs.Objects == 4 && Needs.ObjectBytes == 1280);
  }
  // Error 8 with the largest pool when a new object did not fit after others
  // grew (review F22): three objects needing 1028 bytes in 4256. The rerun's
  // first pieces hold the 1040 bytes needed, with room for the object that
  // did not fit.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(1024, 4256, 4256), PoolErrorCode, 3, 8, 1040, PoolCreation,
        Needs);
    assert(Next && Next->ObjectBytes == 1040 && Needs.Objects == 4);
    assert(4256 / Next->ObjectBytes >= Needs.Objects);
  }
  // Error 9 after error 8 shrank the objects: the share is for twice the most
  // objects any run needed (9, so 18 shares of 3632 bytes), and the objects
  // hold the 3808 bytes needed.
  {
    MemoryNeeds Needs;
    std::optional<FactoryConfig> Next = retryConfig(
        config(8192, 65536, 65536), PoolErrorCode, 8, 24, 0, PoolCreation, Needs);
    assert(Next && Next->ObjectBytes == 3632);
    Next = retryConfig(*Next, ObjectErrorCode, 2, 24, 3808, 0, Needs);
    assert(Next && Next->ObjectBytes == 3808 && Next->PoolBytes == 65536);
    assert(65536 / Next->ObjectBytes >= Needs.Objects);
  }
  // Error 8 with the largest pool, where no smaller objects hold what a run
  // needed: none.
  {
    MemoryNeeds Needs;
    Needs.ObjectBytes = 1072;
    assert(!retryConfig(config(1024, 16384, 16384), PoolErrorCode, 16, 24, 0,
                        PoolCreation, Needs));
  }
  // Error 9 past the largest object, or with objects that leave no room for
  // those already needed: none. Arguments not yet set (UINT64_MAX) count as
  // none.
  {
    MemoryNeeds Needs;
    assert(!retryConfig(config(1024, 4096, 4096), ObjectErrorCode, 2, 24, 5008,
                        0, Needs));
    Needs = MemoryNeeds();
    assert(!retryConfig(config(1024, 4096, 4096), ObjectErrorCode, 4, 24, 1232,
                        0, Needs));
    Needs = MemoryNeeds();
    std::optional<FactoryConfig> Next =
        retryConfig(config(1024, 16384, MiB500), ObjectErrorCode, 3, UINT64_MAX,
                    1072, 0, Needs);
    assert(Next && Next->ObjectBytes == 32768000);
  }
  // Errors other than 8 and 9 never run again.
  {
    MemoryNeeds Needs;
    assert(!retryConfig(config(1024, 16384, MiB500), 3, 3, 24, 0, 0, Needs));
    assert(!retryConfig(config(1024, 16384, MiB500), 2, 3, 24, 0, 0, Needs));
  }

  bool Succeeded = false;
  // An elementwise kernel: 4 objects of 1 MiB each grow in the launch, with
  // no rerun; in a smaller pool the user asked for, they fail at once.
  assert(generate(config(1024, MiB500, MiB500), 4, 1 << 20, Succeeded) == 1 &&
         Succeeded);
  assert(generate(config(1024, 16384, MiB500), 4, 1 << 20, Succeeded) == 1 &&
         !Succeeded);
  // 40 objects of 20000 bytes in 1 MiB: they grow to 32768 bytes each, so the
  // 33rd does not fit; the rerun's first pieces of 20000 hold them all.
  assert(generate(config(1024, 1 << 20, 1 << 20), 40, 20000, Succeeded) == 2 &&
         Succeeded);
  // 60 of them do not fit even so: the runs end in a refusal.
  assert(generate(config(1024, 1 << 20, 1 << 20), 60, 20000, Succeeded) == 2 &&
         !Succeeded);
  // Many small objects fit the largest pool in one run.
  assert(generate(config(1024, MiB500, MiB500), 500, 512, Succeeded) == 1 &&
         Succeeded);
  return 0;
}
