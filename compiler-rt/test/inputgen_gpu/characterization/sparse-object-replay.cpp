// A checked replay keeps the input at the end of a sparse object even after
// generation overwrote it. A write-first range starts at zero, while an
// untouched range between these two recorded regions still gives error 4.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static char *object(Factory &F) {
  void *Args = __ig_prepare_thread(F.data(), sizeof(void *));
  assert(Args);
  void *Field = __ig_pre_load(Args, 0, sizeof(void *), alignof(void *),
                              INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  char *Token;
  std::memcpy(&Token, Field, sizeof(Token));
  return Token;
}

static void *load(char *Token) {
  return __ig_pre_load(Token, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                       INT64_MAX);
}

static uint32_t read(char *Token) {
  void *Address = load(Token);
  assert(!__ig_error_pending());
  uint32_t Word;
  std::memcpy(&Word, Address, sizeof(Word));
  return Word;
}

int main(int, char **Argv) {
  auto Generated = createGenerationFactory({1, 1, 64, 2, 0, 7, 7});
  assert(Generated);
  char *Token = object(Generated.value());
  assert(read(Token + 48) == 7);
  void *Range = __ig_pre_memset(Token + 16, 0, 4);
  assert(!__ig_error_pending());
  std::memset(Range, 61, 4);
  Range = __ig_pre_memset(Token + 48, 0, 4);
  assert(!__ig_error_pending());
  std::memset(Range, 73, 4);
  assert(!writeGenerationRecord(Argv[1], Generated.value()));

  auto Replay = createReplayFactory(Argv[1]);
  assert(Replay);
  Token = object(Replay.value());
  assert(read(Token + 48) == 7);
  assert(read(Token + 16) == 0);
  load(Token + 32);
  assert(inspectLaunchError(Replay.value()).Code ==
         INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
}
