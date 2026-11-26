// The replay image runs the program's own code, with no callbacks. Its setup
// kernel first writes every recorded pointer field, and its entry kernel then
// prepares each thread's result slot, runs the program and stores the result. This runs the
// three runtime functions those kernels call on the host, for both targets,
// with only the hardware register reads substituted: a pointer graph generated
// through the callbacks is recorded, set up in another allocation, and read
// again by plain code that must compute what generation computed. Expected
// addresses come from the struct sizes, not from the shared layout helpers.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.nvptx.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.nvptx.o -o %t.nvptx
// RUN: %t.nvptx %t.nvptx.record
// RUN: %inputgen-gpu-cc -std=c11 -D__AMDGCN__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.amdgpu.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.amdgpu.o -o %t.amdgpu
// RUN: %t.amdgpu %t.amdgpu.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <cstddef>
#include <cstring>
#include <vector>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

// One team of two threads sharing seven 64-byte objects.
static constexpr uint64_t ObjectBytes = 64, Slots = 7, Threads = 2;
// The factory header (120 bytes, padded to 128), the 192-byte launch state
// (its lock alone in the first 128), a 32-byte result slot per thread, a
// 32-byte table row per object after the first, padded to 16, then a 128-byte
// piece row per object after the first.
static constexpr uint64_t HeaderBytes = 128, LaunchBytes = 192, SlotBytes = 32,
                          RowBytes = 32, PieceRowBytes = 128;
static constexpr uint64_t SlotsAt = HeaderBytes + LaunchBytes;
static constexpr uint64_t PoolAt =
    ((SlotsAt + Threads * SlotBytes + RowBytes * (Slots - 1) + 15) &
     ~uint64_t(15)) +
    PieceRowBytes * (Slots - 1);
// A generation's pool is by default 16 objects; a replay's holds exactly the
// recorded objects, packed: object 0 in 16 bytes for its 8 bytes of
// arguments, then every other object at its recorded capacity, the end of its
// last byte the run decided, rounded up to 16: the root's fields reach 48,
// every other object's bytes 16 (version 19).
static constexpr uint64_t GeneratedPoolBytes = 16 * ObjectBytes;
static constexpr uint64_t Capacities[Slots] = {16, 48, 16, 16, 16, 16, 16};
static constexpr uint64_t ReplayPoolBytes = 16 + 48 + 5 * 16;

static uint64_t objectAt(unsigned Object) {
  uint64_t At = PoolAt;
  for (unsigned I = 0; I < Object; ++I)
    At += Capacities[I];
  return At;
}

// How the program reaches memory: through the callbacks, as the generate image
// does, or directly, as the replay image does.
struct Checked {
  static char *pointer(char *Field, int Kind, int Align) {
    char *Value;
    std::memcpy(&Value,
                __ig_pre_load(Field, 0, 8, Align, Kind, INT64_MIN, INT64_MAX),
                8);
    return Value;
  }
  static void setPointer(char *Field, char *Value) {
    std::memcpy(__ig_pre_store(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER),
                &Value, 8);
  }
  static int32_t integer(char *P) {
    int32_t Value;
    std::memcpy(&Value,
                __ig_pre_load(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                              INT64_MAX),
                4);
    return Value;
  }
};

struct Plain {
  static char *pointer(char *Field, int, int) {
    char *Value;
    std::memcpy(&Value, Field, 8);
    return Value;
  }
  static void setPointer(char *Field, char *Value) {
    std::memcpy(Field, &Value, 8);
  }
  static int32_t integer(char *P) {
    int32_t Value;
    std::memcpy(&Value, P, 4);
    return Value;
  }
};

// The program. Its argument points to a root (object 1) with these fields:
//    0  a pointer to two integers (object 2);
//    8  a global pointer to a pointer (object 3) to an integer (object 4);
//   17  a pointer in a packed struct, to an integer (object 5);
//   32  a pointer to an integer (object 6), which the program then overwrites;
//   40  a pointer the program writes before it reads it, so not input.
template <class Memory> static int64_t program(char *Arguments) {
  const int Generic = INPUTGEN_GPU_VALUE_POINTER;
  char *Root = Memory::pointer(Arguments, Generic, 8);
  char *Values = Memory::pointer(Root, Generic, 8);
  char *Indirect =
      Memory::pointer(Root + 8, INPUTGEN_GPU_VALUE_GLOBAL_POINTER, 8);
  char *Leaf = Memory::pointer(Indirect, Generic, 8);
  char *Packed = Memory::pointer(Root + 17, Generic, 1);
  char *Replaced = Memory::pointer(Root + 32, Generic, 8);
  int64_t Sum = Memory::integer(Values) + 3 * Memory::integer(Values + 4) +
                5 * Memory::integer(Leaf) + 7 * Memory::integer(Packed) +
                11 * Memory::integer(Replaced);
  Memory::setPointer(Root + 32, Values + 4);
  Sum += 13 * Memory::integer(Memory::pointer(Root + 32, Generic, 8));
  Memory::setPointer(Root + 40, Leaf);
  Sum += 17 * Memory::integer(Memory::pointer(Root + 40, Generic, 8));
  return Sum;
}

// The recorded pointer fields of the launch, as {object, offset, target}.
static constexpr unsigned Fields[][3] = {{0, 0, 1}, {1, 0, 2},  {1, 8, 3},
                                         {3, 0, 4}, {1, 17, 5}, {1, 32, 6}};

static InputGenGPUResultSlot *slot(uint8_t *Device, unsigned Index) {
  return reinterpret_cast<InputGenGPUResultSlot *>(Device + SlotsAt +
                                                   Index * SlotBytes);
}

static uint32_t launchError(uint8_t *Device) {
  uint64_t Word;
  std::memcpy(&Word,
              Device + HeaderBytes + offsetof(InputGenGPULaunchState, ErrorWord),
              8);
  return uint32_t(Word);
}

static InputGenGPUFactoryPointerRelation *relations(uint8_t *Device) {
  return reinterpret_cast<InputGenGPUFactoryPointerRelation *>(
      Device + SlotsAt + Threads * SlotBytes);
}

int main(int, char **Argv) {
  // Generate through the callbacks, and record.
  auto G = createGenerationFactory({1, Threads, ObjectBytes, Slots, /*Seed=*/3,
                                    /*IntMin=*/1,
                                    /*IntMax=*/1000});
  assert(G && G.value().size() == PoolAt + 3 * GeneratedPoolBytes);
  Factory Generated = std::move(G).value();
  // The threads share the objects: thread 1 reads the field at 32 that thread
  // 0 overwrote, so their results differ.
  int64_t Expected[Threads];
  for (Thread = 0; Thread < Threads; ++Thread) {
    char *A = static_cast<char *>(__ig_prepare_thread(Generated.data(), 8));
    assert(A);
    Expected[Thread] = program<Checked>(A);
    assert(!__ig_error_pending());
  }
  assert(Expected[0] != Expected[1]);
  assert(!writeGenerationRecord(Argv[1], Generated));

  auto R = createReplayFactory(Argv[1]);
  assert(R && !checkNativeReplay(R.value()) &&
         R.value().size() == PoolAt + 3 * ReplayPoolBytes);
  Factory Replay = std::move(R).value();

  // The device's copy is another allocation, so no address in it can be one
  // the host computed. Aligned as the device's is.
  std::vector<uint64_t> Allocation(Replay.size() / 8 + 1);
  uint8_t *Device = reinterpret_cast<uint8_t *>(Allocation.data());
  std::memcpy(Device, Replay.data(), Replay.size());

  // Setup writes each recorded field of the launch, in thread 0 alone, and
  // nothing else: no other byte, and no slot is marked prepared. Thread 1
  // writes nothing.
  std::vector<uint8_t> After(Replay.data(), Replay.data() + Replay.size());
  for (auto &Field : Fields) {
    uint8_t *Target = Device + objectAt(Field[2]);
    std::memcpy(&After[objectAt(Field[0]) + Field[1]], &Target, 8);
  }
  Thread = 1;
  __ig_write_pointer_fields(Device);
  assert(std::memcmp(Device, Replay.data(), Replay.size()) == 0);
  Thread = 0;
  __ig_write_pointer_fields(Device);
  assert(std::memcmp(Device, After.data(), After.size()) == 0);
  for (unsigned I = 0; I < Threads; ++I)
    assert(!slot(Device, I)->Prepared);
  // A thread the factory does not describe writes nothing.
  Thread = Threads;
  __ig_write_pointer_fields(Device);
  assert(std::memcmp(Device, After.data(), After.size()) == 0);

  // The entry kernel's part: prepare each slot, run the program directly on
  // the memory, and store its result with nothing but the slot, even after
  // the unchecked program overwrote the factory header.
  void *Slices[Threads];
  int64_t Results[Threads];
  for (Thread = 0; Thread < Threads; ++Thread) {
    char *A =
        static_cast<char *>(__ig_prepare_replay(Device, 8, &Slices[Thread]));
    assert(A == reinterpret_cast<char *>(Device) + objectAt(0));
    assert(Slices[Thread] == slot(Device, Thread) &&
           slot(Device, Thread)->Prepared);
    Results[Thread] = program<Plain>(A);
    assert(Results[Thread] == Expected[Thread]);
  }
  std::memset(Device, 0xff, HeaderBytes);
  for (Thread = 0; Thread < Threads; ++Thread)
    __ig_store_replay_result(Slices[Thread], uint64_t(Results[Thread]),
                             Results[Thread] < 0 ? UINT64_MAX : 0,
                             INPUTGEN_GPU_VALUE_INTEGER);
  std::memcpy(Replay.data(), Device, Replay.size());
  auto Inspected = inspectThreadResults(Replay);
  assert(Inspected);
  for (unsigned I = 0; I < Threads; ++I)
    assert(Inspected.value()[I].ErrorCode == 0 &&
           Inspected.value()[I].Kind == ResultKind::Integer &&
           int64_t(Inspected.value()[I].ResultBits[0]) == Expected[I]);

  // A relation's target offset is honoured.
  Thread = 0;
  auto Fresh = [&] {
    auto Again = createReplayFactory(Argv[1]);
    assert(Again);
    std::memcpy(Device, Again.value().data(), Again.value().size());
  };
  Fresh();
  relations(Device)[1].TargetOffset = 12;
  __ig_write_pointer_fields(Device);
  uint8_t *Written;
  std::memcpy(&Written, Device + objectAt(1), 8);
  assert(Written == Device + objectAt(2) + 12);
  // One past the target's end, its recorded capacity, is in the same run.
  Fresh();
  relations(Device)[1].TargetOffset = Capacities[2];
  __ig_write_pointer_fields(Device);
  std::memcpy(&Written, Device + objectAt(1), 8);
  assert(Written == Device + objectAt(2) + Capacities[2]);

  // What stops the entry kernel before the program runs. Another argument size
  // is error 1, as in checked replay.
  void *Unused = nullptr;
  Fresh();
  assert(!__ig_prepare_replay(Device, 16, &Unused));
  assert(slot(Device, 0)->Prepared &&
         launchError(Device) == INPUTGEN_GPU_FACTORY_ERROR_LAYOUT);
  // Hardware IDs outside the geometry, another factory version and a factory
  // that is not a replay one leave the slot untouched, so that the host
  // rejects it as one no thread reached. Setup then writes nothing either.
  Fresh();
  Unused = nullptr;
  std::vector<uint8_t> Before(Device, Device + Replay.size());
  Thread = Threads;
  assert(!__ig_prepare_replay(Device, 8, &Unused));
  Thread = 0;
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(Device);
  Header->Version = INPUTGEN_GPU_FACTORY_VERSION - 1;
  assert(!__ig_prepare_replay(Device, 8, &Unused));
  __ig_write_pointer_fields(Device);
  Header->Version = INPUTGEN_GPU_FACTORY_VERSION;
  Header->Mode = INPUTGEN_MODE_GENERATE;
  assert(!__ig_prepare_replay(Device, 8, &Unused));
  __ig_write_pointer_fields(Device);
  Header->Mode = INPUTGEN_MODE_REPLAY;
  assert(std::memcmp(Device, Before.data(), Before.size()) == 0 && !Unused);
}
