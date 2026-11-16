// __ig_pre_memset accepts a range wholly outside the factory or wholly inside
// one live object's data, and marks the object's unseen bytes written; any
// other range touching the factory, or wrapping around the address space, is
// error 3, however large its size. The
// bytes a memset wrote are not input, so replay of the record runs the same
// memset without needing them.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>

using namespace inputgen_gpu;

// One thread, 64-byte objects, two slots, 16 argument bytes.
static Factory generation() {
  auto G = createGenerationFactory({1, 1, 64, 2, /*Seed=*/0});
  assert(G);
  return std::move(G).value();
}

static uint32_t error(Factory &F) {
  return reinterpret_cast<InputGenGPUFactorySliceHeader *>(
             F.data() + inputgenGPUSliceOffset(2, 64, 0))
      ->Error;
}

static uint32_t loadInteger(char *P) {
  return *static_cast<uint32_t *>(__ig_pre_load(
      P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX));
}

static void checkedMemset(char *P, uint64_t Size, int Value) {
  __ig_pre_memset(P, 0, Size);
  if (!__ig_error_pending())
    std::memset(P, Value, Size);
}

// Expects error 3 from one range in a fresh generation factory.
static void rejects(uint64_t Offset, uint64_t Size, int64_t Before = 0) {
  Factory F = generation();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *P = Before ? reinterpret_cast<char *>(F.data()) - Before : A + Offset;
  __ig_pre_memset(P, 0, Size);
  assert(error(F) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

// Runs the same program in both modes: memset bytes are written, not input.
static void program(Factory &F) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  // A read first keeps its input, though a memset overwrites it; replay
  // needs it from the record.
  loadInteger(A);
  checkedMemset(A, 8, 0);
  assert(loadInteger(A) == 0 && loadInteger(A + 4) == 0);
  // Bytes a memset wrote first are not input: no value is generated.
  checkedMemset(A + 8, 8, 1);
  assert(loadInteger(A + 8) == 0x01010101 && loadInteger(A + 12) == 0x01010101);
  assert(!__ig_error_pending());
}

int main(int, char **Argv) {
  std::string Path = Argv[1];

  Factory F = generation();
  program(F);
  assert(!writeGenerationRecord(Path, F));
  auto R = createReplayFactory(Path);
  assert(R);
  F = std::move(R).value();
  program(F);

  // Outside the factory, and a zero size anywhere.
  F = generation();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char Local[32];
  checkedMemset(Local, sizeof(Local), 7);
  __ig_pre_memset(reinterpret_cast<char *>(F.data()) - 100, 0, 0);
  __ig_pre_memset(reinterpret_cast<char *>(F.data()) - 100, 0, 100);
  assert(error(F) == INPUTGEN_GPU_FACTORY_ERROR_NONE);

  // The address alone decides, whatever the address space: the pass calls the
  // callback only for generic and global memory, with the generic address.
  F = generation();
  A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  __ig_pre_memset(A, 1, 1000);
  assert(error(F) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  // Into the factory from below, by one byte or by wrapping around.
  rejects(0, 101, /*Before=*/100);
  rejects(0, UINT64_MAX, /*Before=*/100);
  // A range that wraps around the address space, though it ends below the
  // factory.
  F = generation();
  __ig_prepare_thread(F.data(), 16);
  __ig_pre_memset(reinterpret_cast<void *>(UINTPTR_MAX - 3), 0, 8);
  assert(error(F) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  // The last bytes of the address space, without wrapping.
  F = generation();
  __ig_prepare_thread(F.data(), 16);
  __ig_pre_memset(reinterpret_cast<void *>(UINTPTR_MAX - 3), 0, 4);
  assert(error(F) == INPUTGEN_GPU_FACTORY_ERROR_NONE);
  // Past the end of object 0's 16 argument bytes, or of an object.
  rejects(8, 9);
  rejects(0, 65);
  // Sizes that wrap or exceed any object.
  rejects(0, uint64_t(1) << 63);
  rejects(4, UINT64_MAX);
  // Object 0's mask region, and object 1, which is not allocated yet.
  rejects(64, 1);
  rejects(3 * 64, 1);
  return 0;
}
