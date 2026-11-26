// What the host copies to and from the device, computed here without the
// layout helpers: the header through the piece table, then the pool's three
// regions of PoolBytes, then the globals. Before a launch the host copies the
// part up to the tables, each region up to PoolTop and the globals; after the
// setup kernel the header and the global table; after the program the part up
// to the tables, then each region up to the launch's PoolTop, which here two
// objects whose pieces interleave reach, and nothing when PoolTop is not a
// place in the pool. A factory's untouched bytes stay zero and copied ranges
// keep what they hold when by-value slots are added. The default pool shares
// what half the device's memory, at most 6 GiB, leaves after every other part
// of the factory among its three regions.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static InputGlobal global(const char *Name, size_t Bytes) {
  InputGlobal G;
  G.Name = Name;
  G.AddressSpace = 1;
  G.NameHash = inputgenGPUNameHash(G.Name.data(), G.Name.size());
  G.Bytes.assign(Bytes, 5);
  return G;
}

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

static bool same(FactoryRange R, uint64_t Offset, uint64_t Bytes) {
  return R.Offset == Offset && R.Bytes == Bytes;
}

int main() {
  // One thread, four object ids, objects of 64, a pool of 2048, one global of
  // 20 bytes: the header (120 bytes, padded to 128), the 192-byte launch
  // state (its lock alone in the first 128), one 32-byte result slot, three 32-byte table rows, three 128-byte
  // piece rows; then the pool's regions; then the global table (one 40-byte
  // entry, padded to 48) and the global's bytes, padded to 32.
  const uint64_t PoolAt = 128 + 192 + 32 + 3 * 32 + 3 * 128;
  const uint64_t Pool = 2048, Section = PoolAt + 3 * Pool;
  FactoryConfig Config{1, 1, 64, 4, /*Seed=*/0};
  Config.PoolBytes = Pool;
  auto G = createGenerationFactory(Config, {global("G", 20)});
  assert(G);
  Factory F = std::move(G).value();
  assert(F.size() == Section + 48 + 32);
  assert(same(fixedRange(F), 0, PoolAt));
  // Before the launch: object zero's reservation in each region.
  auto Up = uploadRanges(F);
  assert(Up.size() == 5 && same(Up[0], 0, PoolAt) &&
         same(Up[1], PoolAt, 64) && same(Up[2], PoolAt + Pool, 64) &&
         same(Up[3], PoolAt + 2 * Pool, 64) && same(Up[4], Section, 80));
  auto Setup = globalSetupRanges(F);
  assert(Setup.size() == 2 && same(Setup[0], 0, 120) &&
         same(Setup[1], Section, 48));

  // A and B, then A grown past B: A's pieces and B's interleave, and the pool
  // is used up to 64 + 64 + 64 + 64 = 256.
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *A = loadPointer(Args);
  loadPointer(Args + 8);
  __ig_pre_store(A + 64, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!__ig_error_pending() && launchState(F)->PoolTop == 256);
  auto Down = usedPoolRanges(F);
  assert(Down.size() == 3 && same(Down[0], PoolAt, 256) &&
         same(Down[1], PoolAt + Pool, 256) &&
         same(Down[2], PoolAt + 2 * Pool, 256));
  // A PoolTop that is no place in the pool: nothing to read.
  launchState(F)->PoolTop = Pool + 16;
  assert(usedPoolRanges(F).empty());
  launchState(F)->PoolTop = 72;
  assert(usedPoolRanges(F).empty());

  // By-value slots keep the copied parts and add zeros.
  G = createGenerationFactory(Config, {global("G", 20)});
  assert(G);
  Factory S = std::move(G).value();
  S.data()[PoolAt + 3] = 9;
  assert(!addByValSlots(S, 32));
  assert(S.size() == Section + 80 + 2 * 32);
  assert(S.data()[PoolAt + 3] == 9 && S.data()[Section + 48] == 5 &&
         S.data()[Section + 80] == 0 && header(S)->GlobalCount == 1);

  // The default pool: on 8 GiB the factory takes at most 4 GiB; the other
  // parts are the fixed part, the 80-byte global section, 16 bytes of padding
  // and 2 * 32 bytes of slots.
  const uint64_t GiB = uint64_t(1) << 30;
  uint64_t Others = PoolAt + 80 + 16 + 2 * 32;
  uint64_t Default = defaultPoolBytes(Config, {global("G", 20)}, 32, 8 * GiB);
  assert(Default == ((4 * GiB - Others) / 3 & ~uint64_t(15)));
  assert(3 * Default + Others <= 4 * GiB);
  // At most 6 GiB, whatever the device has; nothing when the other parts
  // leave no room.
  assert(defaultPoolBytes(Config, {}, 0, 80 * GiB) ==
         ((6 * GiB - PoolAt - 16) / 3 & ~uint64_t(15)));
  assert(!defaultPoolBytes(Config, {}, 0, 2 * PoolAt));
  return 0;
}
