// A bounded load checks the current signed value, even for bytes already
// decided by an unbounded load or restored from a record. An intervening
// store can put those same bytes outside the legal range.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static constexpr int Integer = INPUTGEN_GPU_VALUE_INTEGER;
static constexpr int Bounded =
    Integer | INPUTGEN_GPU_VALUE_EXACT_HINT | INPUTGEN_GPU_VALUE_LEGAL;

static int16_t read(void *Token, int Kind, int64_t Min, int64_t Max) {
  const void *Address = __ig_pre_load(Token, 0, 2, 2, Kind, Min, Max);
  assert(!__ig_error_pending());
  int16_t Value;
  std::memcpy(&Value, Address, sizeof(Value));
  return Value;
}

static void rejectOverwrite(Factory &F, void *Token) {
  void *Address = __ig_pre_store(Token, 0, 2, 2, Integer);
  assert(!__ig_error_pending());
  const int16_t Outside = 4;
  std::memcpy(Address, &Outside, sizeof(Outside));
  __ig_pre_load(Token, 0, 2, 2, Bounded, -4, -2);
  auto Results = inspectThreadResults(F);
  assert(__ig_error_pending() && Results &&
         Results.value()[0].ErrorCode == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 64, 1, 0, -3, -3});
  assert(G);
  Factory F = std::move(G).value();
  void *Token = __ig_prepare_thread(F.data(), 8);
  assert(Token);
  assert(read(Token, Integer, INT64_MIN, INT64_MAX) == -3);
  assert(read(Token, Bounded, -4, -2) == -3);
  assert(!writeGenerationRecord(Argv[1], F));
  rejectOverwrite(F, Token);

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  Token = __ig_prepare_thread(Replay.data(), 8);
  assert(Token);
  assert(read(Token, Bounded, -4, -2) == -3);
  rejectOverwrite(Replay, Token);
}
