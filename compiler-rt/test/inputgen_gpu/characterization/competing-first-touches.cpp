// Two callbacks contend for the same or overlapping bytes. The returned data
// and the initial bytes recovered by checked replay must match a serial order.
// Pause either contender during its first touch, then let its peer enter the
// runtime. The program's writes run after both callbacks to avoid racing the
// program's memory operations as well as its first touches.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -DINPUTGEN_GPU_TEST_HOOKS -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -pthread -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static thread_local bool Pause;
static std::atomic<bool> AtFirstTouch, PeerProgress;

static void waitFor(const std::atomic<bool> &Flag) {
  auto Deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (!Flag.load(std::memory_order_relaxed)) {
    assert(std::chrono::steady_clock::now() < Deadline);
    std::this_thread::yield();
  }
}

extern "C" void inputgen_test_hook(int Point) {
  if (Point == 0 && Pause) {
    AtFirstTouch.store(true, std::memory_order_relaxed);
    waitFor(PeerProgress);
  }
  // Let the initiator resume once its peer has reached the slow-path wait.
  if (Point == 3 && !Pause)
    PeerProgress.store(true, std::memory_order_relaxed);
}

enum Schedule { LeftThenRight, RightThenLeft, PauseLeft, PauseRight };

template <class Callback> static void runPair(Schedule Order, Callback Run) {
  unsigned First = Order == LeftThenRight || Order == PauseLeft ? 0 : 1;
  if (Order == LeftThenRight || Order == RightThenLeft) {
    Thread = First;
    Run(First);
    Thread = 1 - First;
    Run(1 - First);
    return;
  }
  AtFirstTouch.store(false, std::memory_order_relaxed);
  PeerProgress.store(false, std::memory_order_relaxed);
  std::thread Initiator([&] {
    Thread = First;
    Pause = true;
    Run(First);
  });
  std::thread Peer([&] {
    Thread = 1 - First;
    waitFor(AtFirstTouch);
    Run(1 - First);
    PeerProgress.store(true, std::memory_order_relaxed);
  });
  Initiator.join();
  Peer.join();
}

static Factory factory() {
  auto F = createGenerationFactory({1, 2, 64, 4, /*Seed=*/37, 0, 1048576});
  assert(F);
  return std::move(F).value();
}

static char *arguments(Factory &F) {
  Thread = 0;
  auto *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  Thread = 1;
  assert(Args && __ig_prepare_thread(F.data(), 16));
  return Args;
}

constexpr int Integer = INPUTGEN_GPU_VALUE_INTEGER;
constexpr int Pointer = INPUTGEN_GPU_VALUE_POINTER;

static void *load(char *P, unsigned Size, int Kind = Integer) {
  return __ig_pre_load(P, 0, Size, 1, Kind, INT64_MIN, INT64_MAX);
}

static char *pointee(char *Args) {
  void *Address = load(Args, sizeof(char *), Pointer);
  assert(Address != Args && !__ig_error_pending());
  char *Target;
  std::memcpy(&Target, Address, sizeof(Target));
  return Target;
}

struct Access {
  unsigned Offset;
  unsigned Size;
  int Kind = Integer;
  bool Store = false;
};

struct Observation {
  std::array<uint64_t, 2> Returned{};
  std::vector<unsigned char> Initial;

  bool operator==(const Observation &Other) const {
    return Returned == Other.Returned && Initial == Other.Initial;
  }
};

static Observation observe(const std::array<Access, 2> &Pair, Schedule Order,
                           const char *Record) {
  Factory F = factory();
  char *Base = pointee(arguments(F));
  Observation Seen;
  std::array<void *, 2> Pending{};
  runPair(Order, [&](unsigned I) {
    const Access &A = Pair[I];
    char *P = Base + A.Offset;
    if (A.Store) {
      Pending[I] = __ig_pre_store(P, 0, A.Size, 1, A.Kind);
      assert(Pending[I] != P);
    } else {
      void *Address = load(P, A.Size, A.Kind);
      assert(Address != P);
      std::memcpy(&Seen.Returned[I], Address, A.Size);
    }
  });
  assert(!__ig_error_pending());
  for (unsigned I = 0; I < Pair.size(); ++I)
    if (Pending[I])
      std::memset(Pending[I], 0x55 + I, Pair[I].Size);

  assert(!writeGenerationRecord(Record, F));
  auto R = createReplayFactory(Record);
  assert(R);
  Base = pointee(arguments(R.value()));
  unsigned Begin = std::min(Pair[0].Offset, Pair[1].Offset);
  unsigned End =
      std::max(Pair[0].Offset + Pair[0].Size, Pair[1].Offset + Pair[1].Size);
  for (unsigned I = Begin; I != End; ++I) {
    void *Address = load(Base + I, 1);
    assert(Address != Base + I && !__ig_error_pending());
    Seen.Initial.push_back(*static_cast<unsigned char *>(Address));
  }
  for (unsigned I = 0; I < Pair.size(); ++I)
    if (!Pair[I].Store)
      assert(std::memcmp(&Seen.Returned[I],
                         Seen.Initial.data() + (Pair[I].Offset - Begin),
                         Pair[I].Size) == 0);
  return Seen;
}

// A scalar can observe a pointer field's bytes once the pointer first touch
// has made a relation. A pointer load following a scalar first touch on the
// same bytes instead reports the type error.
static void pointerAgainstScalar(Schedule Order) {
  Factory F = factory();
  char *Args = arguments(F);
  std::array<void *, 2> Addresses;
  runPair(Order, [&](unsigned I) {
    Addresses[I] = load(Args, sizeof(char *), I == 0 ? Integer : Pointer);
  });
  assert(Addresses[0] != Args);
  auto Results = inspectThreadResults(F);
  assert(Results && Results.value()[0].ErrorCode == 0);
  if (Addresses[1] == Args) {
    assert(Results.value()[1].ErrorCode == 5);
    return;
  }
  assert(Results.value()[1].ErrorCode == 0);
  char *Target;
  uint64_t Scalar;
  std::memcpy(&Target, Addresses[1], sizeof(Target));
  std::memcpy(&Scalar, Addresses[0], sizeof(Scalar));
  assert(Scalar == reinterpret_cast<uintptr_t>(Target));
  assert(load(Target, 4) != Target && !__ig_error_pending());
}

int main(int, char **Argv) {
  const std::array<Access, 2> Cases[] = {
      {{{13, 8}, {13, 8}}},
      {{{13, 8}, {16, 4}}},
      {{{13, 8}, {13, 4, INPUTGEN_GPU_VALUE_FLOAT}}},
      {{{13, 8}, {16, 4, Integer, true}}},
      {{{13, 8, Integer, true}, {16, 4, Integer, true}}},
      // Both callbacks need bytes beyond the original object capacity.
      {{{100, 8}, {104, 4}}},
  };
  for (const auto &Pair : Cases) {
    const auto Left = observe(Pair, LeftThenRight, Argv[1]);
    const auto Right = observe(Pair, RightThenLeft, Argv[1]);
    for (Schedule Order : {PauseLeft, PauseRight}) {
      const auto Contended = observe(Pair, Order, Argv[1]);
      assert(Contended == Left || Contended == Right);
    }
  }
  for (Schedule Order : {LeftThenRight, RightThenLeft, PauseLeft, PauseRight})
    pointerAgainstScalar(Order);
}
