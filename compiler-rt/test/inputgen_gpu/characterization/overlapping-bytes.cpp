// A read fabricates only previously unseen bytes, and partial stores preserve
// only bytes that were already input. Pin this through callbacks and replay.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <string>
#include <cstring>

using namespace inputgen_gpu;

// Each helper accesses memory only through what a successful callback gives,
// as the instrumented program does: a failed one gives back its token.
static void read(char *P, unsigned Size, unsigned char *Out) {
  void *Checked = __ig_pre_load(P, 0, Size, 1, 1, INT64_MIN, INT64_MAX);
  if (!__ig_error_pending())
    std::memcpy(Out, Checked, Size);
}

static void write(char *P, const unsigned char *Data, unsigned Size) {
  void *Checked = __ig_pre_store(P, 0, Size, 1, 1);
  if (!__ig_error_pending())
    std::memcpy(Checked, Data, Size);
}

static void trace(Factory &F) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  assert(A);
  unsigned char Seen[8];
  // Seed 0 gives the field at 2 the value 7 and the one at 0 the value 5.
  read(A + 2, 2, Seen);
  assert(Seen[0] == 7 && Seen[1] == 0);
  // First two bytes are new; previously read bytes keep their original value.
  read(A, 4, Seen);
  const unsigned char Before[] = {5, 0, 7, 0};
  assert(std::memcmp(Seen, Before, 4) == 0);
  const unsigned char Written[] = {21, 22, 23, 24};
  // Two input bytes are overwritten and two unseen bytes are written first.
  write(A + 2, Written, 4);
  read(A, 8, Seen);
  const unsigned char After[] = {5, 0, 21, 22, 23, 24, 0, 0};
  assert(std::memcmp(Seen, After, 8) == 0);
  const unsigned char Again[] = {31, 32, 33, 34};
  write(A, Again, 4);
  assert(!__ig_error_pending());
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 64, 1, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  trace(F);
  assert(!writeGenerationRecord(Argv[1], F));
  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  trace(Replay);

  // Bytes 4..5 were written first by a store, so the record keeps them with 0
  // as their initial value: reading them before that store on a fresh replay,
  // as another thread may, reads 0.
  R = createReplayFactory(Argv[1]);
  assert(R);
  Replay = std::move(R).value();
  char *A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  unsigned char Seen[2];
  read(A + 4, 2, Seen);
  assert(Seen[0] == 0 && Seen[1] == 0 && !__ig_error_pending());

  // A pointer field stored first has no initial value, so loading it before
  // that store on a replay is a mismatch.
  G = createGenerationFactory({1, 1, 64, 1, /*Seed=*/0});
  assert(G);
  F = std::move(G).value();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  void *Field = __ig_pre_store(A + 8, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER);
  std::memcpy(Field, &A, 8);
  assert(!__ig_error_pending());
  const std::string PointerRecord = std::string(Argv[1]) + ".pointer";
  assert(!writeGenerationRecord(PointerRecord, F));
  R = createReplayFactory(PointerRecord);
  assert(R);
  Replay = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 16));
  __ig_pre_load(A + 8, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                INT64_MAX);
  auto Results = inspectThreadResults(Replay);
  assert(Results && Results.value()[0].ErrorCode == 4);
}
