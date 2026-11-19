// Check the encoding of the pointers the generate image gives the program: each
// field at its limits, carry and borrow into the check bits, the tags, and the
// launch-wide limit on object slots, which only the token modes need.
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include \
// RUN:   -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp \
// RUN:   %s -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>

using namespace inputgen_gpu;

static void roundTrip(uint64_t Id, int64_t Offset) {
  uint64_t Token = inputgenGPUEncodePointer(Id, Offset);
  assert(inputgenGPUHasPointerTag(Token));
  uint64_t DecodedId = ~0ull;
  int64_t DecodedOffset = 0;
  assert(inputgenGPUDecodePointer(Token, &DecodedId, &DecodedOffset));
  assert(DecodedId == Id && DecodedOffset == Offset);
}

static void checkLayout() {
  // Object 0 of thread 0, and the fields at their limits.
  assert(inputgenGPUEncodePointer(0, 0) == 0x4000000b00000000ull);
  const uint64_t MaxId = INPUTGEN_GPU_MAX_OBJECT_SLOTS - 1;
  const int64_t MinOffset = -((int64_t)1 << 32);
  const int64_t MaxOffset = ((int64_t)1 << 32) - 1;
  for (uint64_t Id : {(uint64_t)0, (uint64_t)1, (uint64_t)12345, MaxId})
    for (int64_t Offset : {MinOffset, (int64_t)-1, (int64_t)0, (int64_t)1,
                           (int64_t)0xfffffff0, MaxOffset})
      roundTrip(Id, Offset);
  assert(inputgenGPUEncodePointer(MaxId, MaxOffset) == 0x7ffffffbffffffffull);
  assert(inputgenGPUEncodePointer(0, MinOffset) == 0x4000000a00000000ull);

  // Alignment and order within an object are the offset's.
  assert(inputgenGPUEncodePointer(7, 0) % 16 == 0);
  assert(inputgenGPUEncodePointer(7, 4) - inputgenGPUEncodePointer(7, 0) == 4);
  assert(inputgenGPUEncodePointer(7, -4) < inputgenGPUEncodePointer(7, 0));

  // Leaving the offset field carries into, or borrows from, the check bits.
  uint64_t Id, Unused;
  int64_t Offset;
  (void)Unused;
  assert(!inputgenGPUDecodePointer(inputgenGPUEncodePointer(3, MaxOffset) + 1,
                                   &Id, &Offset));
  assert(!inputgenGPUDecodePointer(inputgenGPUEncodePointer(3, MinOffset) - 1,
                                   &Id, &Offset));
  // A stride of 2^36 keeps the check bits: the documented limit.
  assert(inputgenGPUDecodePointer(inputgenGPUEncodePointer(3, 0) + (1ull << 36),
                                  &Id, &Offset) &&
         Id == 4 && Offset == 0);

  // Only tag 01 is a token.
  for (uint64_t Tag = 0; Tag < 4; ++Tag)
    assert(inputgenGPUHasPointerTag(Tag << 62 | 0x0000000b00000000ull) ==
           (Tag == 1));
  // Real addresses on NVPTX and AMDGPU carry no tag.
  assert(!inputgenGPUHasPointerTag(0x00007fb69dfffc88ull));
  assert(!inputgenGPUHasPointerTag((1ull << 49) - 1));
  assert(!inputgenGPUHasPointerTag(0xffff800000000000ull));
}

static FactoryConfig geometry(uint32_t Threads, uint32_t ObjectsPerThread) {
  FactoryConfig Config;
  Config.NumTeamsX = Config.NumTeamsY = Config.NumTeamsZ = 1;
  Config.NumThreadsX = Threads;
  Config.NumThreadsY = Config.NumThreadsZ = 1;
  Config.ObjectBytes = 16;
  Config.ObjectsPerThread = ObjectsPerThread;
  return Config;
}

// Each slot of the launch needs its own id, so generate and checked replay
// allow at most 2^26; native replay, which has no tokens, does not ask.
static void checkSlotLimit() {
  assert(!checkPointerIds(geometry(1u << 16, 1u << 10)));
  Error TooMany = checkPointerIds(geometry((1u << 16) + 1, 1u << 10));
  assert(TooMany && TooMany.message().find("too many object slots") !=
                        std::string::npos);
  assert(validateGenerationConfig(geometry((1u << 16) + 1, 1u << 10)));
  assert(!validateGenerationConfig(geometry(1u << 16, 1u << 10)));
}

int main() {
  checkLayout();
  checkSlotLimit();
  return 0;
}
