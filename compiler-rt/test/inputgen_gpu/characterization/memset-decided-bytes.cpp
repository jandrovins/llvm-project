// Inspect a mixed-range memset after its callback and before the program's
// write. Only the previously unseen byte starts at zero. A second callback
// over the now-decided range leaves the program's bytes in place. Checked
// replay starts with the original input and the write-first zero.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <array>
#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static void *load(char *P, unsigned Size) {
  void *Address = __ig_pre_load(P, 0, Size, 1, INPUTGEN_GPU_VALUE_INTEGER,
                               INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  return Address;
}

static std::array<unsigned char, 4> readRange(char *P) {
  std::array<unsigned char, 4> Bytes;
  std::memcpy(Bytes.data(), load(P, Bytes.size()), Bytes.size());
  return Bytes;
}

static void program(char *A) {
  // Read the two outside bytes. Store to byte 1, leaving byte 2 unseen in
  // generation, and then issue a memset spanning all four bytes.
  assert(*static_cast<unsigned char *>(load(A, 1)) == 42);
  assert(*static_cast<unsigned char *>(load(A + 3, 1)) == 42);
  void *Store = __ig_pre_store(A + 1, 0, 1, 1, INPUTGEN_GPU_VALUE_INTEGER);
  assert(!__ig_error_pending());
  *static_cast<unsigned char *>(Store) = 73;

  void *Pending = __ig_pre_memset(A, 0, 4);
  assert(!__ig_error_pending());
  assert(*static_cast<unsigned char *>(load(A + 2, 1)) == 0);
  const std::array<unsigned char, 4> Before = {42, 73, 0, 42};
  assert(readRange(A) == Before);
  std::memset(Pending, 91, 4);

  Pending = __ig_pre_memset(A, 0, 4);
  assert(!__ig_error_pending());
  const std::array<unsigned char, 4> After = {91, 91, 91, 91};
  assert(readRange(A) == After);
  std::memset(Pending, 19, 4);
  const std::array<unsigned char, 4> Final = {19, 19, 19, 19};
  assert(readRange(A) == Final);
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 64, 1, 0, 42, 42});
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(A);
  program(A);
  assert(!writeGenerationRecord(Argv[1], F));

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  A = static_cast<char *>(__ig_prepare_thread(Replay.data(), 8));
  assert(A);
  const std::array<unsigned char, 4> Initial = {42, 0, 0, 42};
  assert(readRange(A) == Initial);
  program(A);
}
