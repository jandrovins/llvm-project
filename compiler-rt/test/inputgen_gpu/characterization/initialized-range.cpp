// A range with no representable value matters only for previously unseen
// bytes. Reads of stored bytes and replayed input must not regenerate them.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

// Each helper accesses memory only through what a successful callback gives,
// as the instrumented program does: a failed one gives back its token.
static unsigned char readByte(char *P) {
  void *Checked = __ig_pre_load(P, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER,
                                INT64_MIN, INT64_MAX);
  return __ig_error_pending() ? 0 : *static_cast<unsigned char *>(Checked);
}

static void storeByte(char *P) {
  void *Checked = __ig_pre_store(P, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER);
  if (!__ig_error_pending())
    *static_cast<unsigned char *>(Checked) = 73;
}

static void checkError(const Factory &F, unsigned Code) {
  auto Results = inspectThreadResults(F);
  assert(Results && Results.value()[0].ErrorCode == Code);
  assert(__ig_error_pending());
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 32, 1, 7, 256, 511});
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  assert(A);
  unsigned char Expected[4];
  std::memcpy(Expected,
              __ig_pre_load(A, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                            INT64_MAX),
              sizeof(Expected));
  for (unsigned I = 0; I < sizeof(Expected); ++I)
    assert(readByte(A + I) == Expected[I]);
  storeByte(A + 8);
  assert(readByte(A + 8) == 73 && !__ig_error_pending());
  assert(!writeGenerationRecord(Argv[1], F));

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  assert(A);
  // No value in [256, 511] fits an int8_t, but these bytes are recorded input.
  for (unsigned I = 0; I < sizeof(Expected); ++I)
    assert(readByte(A + I) == Expected[I]);
  storeByte(A + 8);
  assert(readByte(A + 8) == 73 && !__ig_error_pending());
  // An unseen byte on replay is error 4, even with an incompatible range.
  readByte(A + 9);
  checkError(Replay, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);

  R = createReplayFactory(Argv[1]);
  assert(R);
  Replay = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  // The generated store wrote the byte first: the record keeps it with 0 as
  // its initial value, which a read before the store reads.
  assert(readByte(A + 8) == 0 && !__ig_error_pending());

  A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  readByte(A + 9);
  checkError(F, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
}
