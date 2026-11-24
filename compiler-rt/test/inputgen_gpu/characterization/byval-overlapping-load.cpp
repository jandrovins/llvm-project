// A wide by-value load keeps a thread's private byte and fills its missing
// byte from shared input. A later bool load checks the slot's value, even
// when the shared input at that offset is already decided and is a valid bool.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <array>
#include <cassert>
#include <cstring>
#include <vector>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

static const InputGenGPUByValSlot Slot = {0, 0, 2};

static char *argument(Factory &F, unsigned T) {
  Thread = T;
  void *Args = __ig_prepare_thread(F.data(), sizeof(void *));
  assert(Args);
  void *Address =
      __ig_pre_load(Args, 0, sizeof(void *), alignof(void *),
                    INPUTGEN_GPU_VALUE_BYVAL_POINTER, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  char *Token;
  std::memcpy(&Token, Address, sizeof(Token));
  return Token;
}

static std::array<unsigned char, 2> loadPair(char *Token) {
  std::array<unsigned char, 2> Bytes;
  void *Address = __ig_pre_load(Token, 0, Bytes.size(), 1,
                               INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  std::memcpy(Bytes.data(), Address, Bytes.size());
  return Bytes;
}

static void program(Factory &F) {
  std::vector<uint8_t> Table(sizeof(Slot));
  std::memcpy(Table.data(), &Slot, sizeof(Slot));
  auto Bytes = byValSlotBytes(Table);
  assert(Bytes && !addByValSlots(F, Bytes.value()));
  __ig_set_byval_slots(&Slot, 1);

  // Thread 0 supplies its own high byte before reading the pair. Thread 1
  // first reads the high byte on its own, drawing 1 in generation. Had thread
  // 0 drawn the whole pair, the shared high byte would be 0. Thread 2 fills
  // its missing byte after both shared bytes have been decided.
  const std::array<unsigned char, 2> Original = {1, 1};
  for (unsigned T = 0; T < 3; ++T) {
    char *Token = argument(F, T);
    if (T == 1) {
      void *Address = __ig_pre_load(Token + 1, 0, 1, 1,
                                   INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                                   INT64_MAX);
      assert(!__ig_error_pending() &&
             *static_cast<unsigned char *>(Address) == 1);
      assert(loadPair(Token) == Original);
      continue;
    }
    const auto Private = static_cast<unsigned char>(73 + T);
    void *Address =
        __ig_pre_store(Token + 1, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER);
    assert(!__ig_error_pending());
    *static_cast<unsigned char *>(Address) = Private;
    const std::array<unsigned char, 2> Expected = {1, Private};
    assert(loadPair(Token) == Expected);
    assert(loadPair(Token) == Expected);
  }
}

static void checkBool(Factory &F) {
  const int Bool = INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_BOOL_BYTES;
  char *Token = argument(F, 1);
  void *Address = __ig_pre_load(Token + 1, 0, 1, 1, Bool, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending() && *static_cast<unsigned char *>(Address) == 1);
  Token = argument(F, 2);
  __ig_pre_load(Token + 1, 0, 1, 1, Bool, INT64_MIN, INT64_MAX);
  auto Results = inspectThreadResults(F);
  assert(__ig_error_pending() && Results &&
         Results.value()[2].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 3, 64, 2, 0, 1, 1});
  assert(G);
  Factory F = std::move(G).value();
  program(F);
  assert(!writeGenerationRecord(Argv[1], F));
  checkBool(F);

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  program(Replay);
  checkBool(Replay);
}
