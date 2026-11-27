// First touches decide bytes by claiming their marks: an unlocked access whose
// marks lie in one 64-bit mark word claims them with one compare-and-swap, and
// everything else claims them under the launch lock, the whole range at once.
// Each case holds one thread at a runtime hook point, lets a peer run, and
// checks what the peer may do meanwhile (finish, or wait: hook point 3), then
// the marks in the factory itself (the record writer drops a CLAIMED mark, so a
// record could not show one left behind), the values and the error.
//   0  neighbouring bytes of one mark word, claimed by two threads at once
//   1  a bounded load rejecting its draw, against a store waiting on its bytes:
//      the store sees the error before it can write
//   2  an owner whose draw fails gives its byte back to a waiting valid load
//   3  a pointer field whose relation fails (no object id left), with a second
//      pointer load of it waiting: both fail, the field stays unseen
//   4  checked replay: a load of a byte the record omits, against a store
//   5  a fill across two pieces apart decides all its bytes at once
//   6  a first touch across two mark words, against one-word touches of each
//   7  an access that grows its object still records what it needed after
//      another thread's error 8 (the driver sizes its rerun from it)
//   8  a bounded by-value load whose slot holds one byte draws only the other
//      shared byte, publishes it, and checks the slot
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -DINPUTGEN_GPU_TEST_HOOKS -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -pthread -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "Inputs/launch.h"
#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <thread>
#include <vector>

using namespace inputgen_gpu;

static thread_local unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static constexpr auto Relaxed = std::memory_order_relaxed;
static thread_local bool Pausing;
static std::atomic<int> PausePoint{-1};
static std::atomic<int> Paused{0}, Resume{0}, PeerWaited{0};
extern "C" void inputgen_test_hook(int Point) {
  if (Point == 3 && !Pausing) {
    PeerWaited.store(1, Relaxed);
    return;
  }
  if (!Pausing || Point != PausePoint.load(Relaxed) || Paused.load(Relaxed))
    return;
  Paused.store(1, Relaxed);
  while (!Resume.load(Relaxed))
    std::this_thread::yield();
}

static int Case = -1;
static void check(bool Ok, const char *What) {
  if (Ok)
    return;
  std::fprintf(stderr, "FAILED (case %d): %s\n", Case, What);
  Resume.store(1, Relaxed);
  std::_Exit(1);
}

static bool waitFor(const std::atomic<int> &Flag, int Milliseconds = 3000) {
  auto End = std::chrono::steady_clock::now() +
             std::chrono::milliseconds(Milliseconds);
  while (!Flag.load(Relaxed)) {
    if (std::chrono::steady_clock::now() > End)
      return false;
    std::this_thread::yield();
  }
  return true;
}

enum Peer { PeerFinishes, PeerWaits };

// Run Owner as thread 0, held at hook point Point; once it is held, run Peer
// as thread 1, which must either finish while the owner is held or wait (reach
// hook point 3 and not finish). Then let the owner go, and wait for both.
static void hold(int Point, std::function<void()> Owner,
                 std::function<void()> PeerBody, Peer Expected) {
  PausePoint.store(Point, Relaxed);
  Paused.store(0, Relaxed);
  Resume.store(0, Relaxed);
  PeerWaited.store(0, Relaxed);
  std::atomic<int> PeerDone{0};
  std::thread O([&] {
    Thread = 0;
    Pausing = true;
    Owner();
    Pausing = false;
  });
  check(waitFor(Paused), "the owner reached its hook point");
  std::thread P([&] {
    Thread = 1;
    PeerBody();
    PeerDone.store(1, Relaxed);
  });
  if (Expected == PeerFinishes) {
    check(waitFor(PeerDone), "the peer finished while the owner was held");
  } else {
    check(waitFor(PeerWaited), "the peer waited");
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    check(!PeerDone.load(Relaxed), "the peer still waits");
  }
  Resume.store(1, Relaxed);
  O.join();
  P.join();
  PausePoint.store(-1, Relaxed);
}

static Factory generation(uint64_t Seed, int64_t IntMin, int64_t IntMax,
                          uint32_t MaxObjects = 8, uint64_t PoolBytes = 0) {
  FactoryConfig Config{1, 2, 64, MaxObjects, Seed, IntMin, IntMax};
  Config.PoolBytes = PoolBytes;
  Config.MaxPoolBytes = PoolBytes;
  auto G = createGenerationFactory(Config);
  check(!!G, "factory");
  return std::move(G).value();
}

// Both threads' object zero, of ArgumentBytes bytes.
static char *arguments(Factory &F, uint64_t ArgumentBytes = 16) {
  Thread = 1;
  check(__ig_prepare_thread(F.data(), ArgumentBytes) != nullptr, "prepare 1");
  Thread = 0;
  auto *A = static_cast<char *>(__ig_prepare_thread(F.data(), ArgumentBytes));
  check(A != nullptr, "prepare 0");
  return A;
}

constexpr int Integer = INPUTGEN_GPU_VALUE_INTEGER;
static void *load(char *P, unsigned Size, int Kind = Integer) {
  return __ig_pre_load(P, 0, Size, 1, Kind, INT64_MIN, INT64_MAX);
}
static void *store(char *P, unsigned Size) {
  return __ig_pre_store(P, 0, Size, 1, Integer);
}
static char *pointee(char *Field) {
  void *Address = __ig_pre_load(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER,
                                INT64_MIN, INT64_MAX);
  check(!__ig_error_pending(), "pointer load");
  char *Token;
  std::memcpy(&Token, Address, sizeof(Token));
  return Token;
}

static uint8_t markAt(Factory &F, uint32_t Object, uint64_t Offset) {
  return objectData(F, Object, Offset)[header(F)->PoolBytes];
}
static uint8_t byteAt(Factory &F, uint32_t Object, uint64_t Offset) {
  return objectData(F, Object, Offset)[0];
}

int main(int, char **Argv) {
  // 0: neighbouring bytes of one mark word, in either order. The held owner
  // has claimed its byte and written it; the peer's byte is another of the
  // same word, which it claims and publishes while the owner is held.
  for (unsigned First = 0; First < 2; ++First) {
    Case = 0;
    Factory Serial = generation(11, 0, 255);
    char *S = arguments(Serial);
    uint8_t Expected[2];
    for (unsigned I = 0; I < 2; ++I)
      std::memcpy(&Expected[I], load(S + I, 1), 1);
    Factory F = generation(11, 0, 255);
    char *A = arguments(F);
    uint8_t Got[2];
    hold(
        0, [&] { std::memcpy(&Got[First], load(A + First, 1), 1); },
        [&] { std::memcpy(&Got[1 - First], load(A + 1 - First, 1), 1); },
        PeerFinishes);
    check(!__ig_error_pending(), "no error");
    for (unsigned I = 0; I < 2; ++I) {
      check(Got[I] == Expected[I], "each byte has its serial value");
      check(markAt(F, 0, I) == INPUTGEN_GPU_BYTE_INPUT, "each byte is input");
    }
  }

  // 1: byte 0 written and holding 73, bytes 1 and 2 unseen. A two-byte bool
  // load at 0 draws byte 1 and rejects byte 0; held after its draw, before its
  // check, a two-byte store at 1 waits for byte 1, and once it may go on the
  // error is already reported, so the store's own check stops its write.
  {
    Case = 1;
    Factory F = generation(3, 0, 1);
    char *A = arguments(F);
    *static_cast<uint8_t *>(store(A, 1)) = 73;
    int StoreSawError = -1;
    hold(
        0,
        [&] {
          load(A, 2, INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_BOOL_BYTES);
        },
        [&] {
          store(A + 1, 2);
          StoreSawError = __ig_error_pending();
        },
        PeerWaits);
    check(StoreSawError == 1, "the store saw the error before writing");
    check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE, "error 5");
    check(markAt(F, 0, 1) == INPUTGEN_GPU_BYTE_INPUT &&
              markAt(F, 0, 2) == INPUTGEN_GPU_BYTE_WRITTEN,
          "the drawn byte is input, the store's own written");
  }

  // 2: every integer is 256. A one-byte load holds no value of the range: its
  // owner, held after its claim, reports error 5 and gives the byte back. A
  // two-byte load of the same byte waits, then claims both bytes and draws 256.
  // A byte only a failing owner touched stays unseen.
  {
    Case = 2;
    Factory F = generation(5, 256, 256);
    char *A = arguments(F);
    uint16_t Value = 0;
    hold(
        5, [&] { load(A + 4, 1); },
        [&] { std::memcpy(&Value, load(A + 4, 2), 2); }, PeerWaits);
    Thread = 0;
    load(A + 8, 1);
    check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE, "error 5");
    check(Value == 256, "the waiting load drew its value");
    check(markAt(F, 0, 4) == INPUTGEN_GPU_BYTE_INPUT &&
              markAt(F, 0, 5) == INPUTGEN_GPU_BYTE_INPUT,
          "the waiting load's bytes are input");
    check(markAt(F, 0, 8) == INPUTGEN_GPU_BYTE_UNSEEN,
          "a byte only a failing owner touched is unseen");
  }

  // 3: one object id, object zero's: a pointer field's relation cannot be
  // made. Its owner, held under the lock after claiming the field, reports
  // error 2 and gives it back; a second pointer load of the field waits, then
  // claims it and fails the same way. The field stays unseen.
  {
    Case = 3;
    Factory F = generation(7, 0, 16, /*MaxObjects=*/1);
    char *A = arguments(F);
    auto Pointer = [&] {
      __ig_pre_load(A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                    INT64_MAX);
    };
    hold(5, Pointer, Pointer, PeerWaits);
    check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_CAPACITY, "error 2");
    for (unsigned I = 0; I < 8; ++I)
      check(markAt(F, 0, I) == INPUTGEN_GPU_BYTE_UNSEEN, "the field is unseen");
  }

  // 4: checked replay of a record that holds bytes 0 to 3 but not 8 to 11. A
  // load of byte 8 claims it under the lock and is held before it reports
  // error 4; a store to it waits for the lock, and sees the error when it may
  // go on.
  {
    Case = 4;
    Factory G = generation(9, 0, 16);
    char *A = arguments(G);
    load(A, 4);
    check(!__ig_error_pending() && !writeGenerationRecord(Argv[1], G),
          "record");
    auto R = createReplayFactory(Argv[1]);
    check(!!R, "replay factory");
    Factory F = std::move(R).value();
    char *B = arguments(F);
    int StoreSawError = -1;
    hold(
        5, [&] { load(B + 8, 4); },
        [&] {
          store(B + 8, 4);
          StoreSawError = __ig_error_pending();
        },
        PeerWaits);
    check(StoreSawError == 1, "the store saw error 4");
    check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_REPLAY, "error 4");
  }

  // 5: object 1, of first piece 64 bytes, grows past it after object 2 took
  // the next 64, so its pieces lie apart. A fill of its bytes 32 to 96, across
  // both pieces, claims all of them before it publishes any. Held after its
  // writes, a peer's one-word first touch of the second piece waits. Held after
  // publishing its first piece, a peer reads a byte of the first piece, which
  // is decided, and then first-touches one of the second, which the fill holds:
  // it waits, and finds it written.
  for (int Point : {0, 6}) {
    Case = 5;
    Factory F = generation(13, 0, 16);
    char *A = arguments(F);
    char *X = pointee(A);
    pointee(A + 8);
    load(X + 120, 8);
    check(!__ig_error_pending(), "setup");
    check(objectData(F, 1, 64) != objectData(F, 1, 63) + 1,
          "the object's pieces lie apart");
    std::atomic<int> ReadFirst{0};
    hold(
        Point, [&] { __ig_memset(X + 32, 0, 0x5a, 64, 1, 0); },
        [&] {
          if (Point == 6) {
            load(X + 40, 4);
            check(markAt(F, 1, 40) == INPUTGEN_GPU_BYTE_WRITTEN,
                  "the first piece is published");
            ReadFirst.store(1, Relaxed);
          }
          load(X + 80, 4);
        },
        PeerWaits);
    check(Point != 6 || ReadFirst.load(Relaxed),
          "the peer read the published piece while the fill was held");
    check(!__ig_error_pending(), "no error");
    for (uint64_t I = 32; I < 96; ++I)
      check(markAt(F, 1, I) == INPUTGEN_GPU_BYTE_WRITTEN &&
                byteAt(F, 1, I) == 0x5a,
            "every filled byte is written, with the fill's value");
  }

  // 6: a four-byte load at 6, across two mark words, claims bytes 6 to 9
  // under the lock. Held after its claim, one-byte loads of byte 7 and of byte
  // 8 each wait for it, and read what it drew.
  for (unsigned Byte : {7u, 8u}) {
    Case = 6;
    Factory F = generation(17, 0, 1 << 30);
    char *A = arguments(F);
    uint32_t Wide = 0;
    uint8_t Narrow = 0;
    hold(
        5, [&] { std::memcpy(&Wide, load(A + 6, 4), 4); },
        [&] { std::memcpy(&Narrow, load(A + Byte, 1), 1); }, PeerWaits);
    check(!__ig_error_pending(), "no error");
    check(Narrow == uint8_t(Wide >> (8 * (Byte - 6))),
          "the one-byte load reads the wide load's byte");
    for (unsigned I = 6; I < 10; ++I)
      check(markAt(F, 0, I) == INPUTGEN_GPU_BYTE_INPUT, "the bytes are input");
  }

  // 7: a pool of object zero's 64 bytes and one first piece of 64: object 2
  // does not fit (error 8). An access of thread 1 past object 1 then still
  // grows it as far as it can and records the end it needed.
  {
    Case = 7;
    Factory F = generation(19, 0, 16, 8, /*PoolBytes=*/128);
    char *A = arguments(F);
    char *X = pointee(A);
    __ig_pre_load(A + 8, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                  INT64_MAX);
    check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_POOL, "error 8");
    Thread = 1;
    load(X + 100, 4);
    check(launchState(F)->NeededObjectBytes == 112,
          "the growth recorded the end it needed");
  }

  // 8: a by-value struct of two bytes. Thread 0 writes 73 to its own copy of
  // the high byte, then loads both bytes as a two-byte bool: the shared low
  // byte, unseen, is claimed, drawn and published as input; the shared high
  // byte, which the slot holds, is left unseen; the slot's 73 is error 5.
  {
    Case = 8;
    Factory F = generation(23, 0, 1);
    static const InputGenGPUByValSlot Slot = {0, 0, 2};
    std::vector<uint8_t> Table(sizeof(Slot));
    std::memcpy(Table.data(), &Slot, sizeof(Slot));
    auto Bytes = byValSlotBytes(Table);
    check(Bytes && !addByValSlots(F, Bytes.value()), "by-value slots");
    __ig_set_byval_slots(&Slot, 1);
    Thread = 0;
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
    void *Field = __ig_pre_load(A, 0, 8, 8, INPUTGEN_GPU_VALUE_BYVAL_POINTER,
                                INT64_MIN, INT64_MAX);
    check(!__ig_error_pending(), "by-value argument");
    char *Token;
    std::memcpy(&Token, Field, sizeof(Token));
    *static_cast<uint8_t *>(store(Token + 1, 1)) = 73;
    load(Token, 2, INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_BOOL_BYTES);
    check(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE, "error 5");
    check(markAt(F, 1, 0) == INPUTGEN_GPU_BYTE_INPUT && byteAt(F, 1, 0) <= 1,
          "the shared low byte is drawn and input");
    check(markAt(F, 1, 1) == INPUTGEN_GPU_BYTE_UNSEEN,
          "the shared high byte, which the slot holds, is unseen");
    __ig_set_byval_slots(nullptr, 0);
  }
  return 0;
}
