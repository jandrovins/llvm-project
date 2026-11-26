// The piece table of a generation comes back from the device, in memory user
// code shares, so the host checks every row before it reads an object through
// it: a corrupted first capacity, end, base, skipped piece, overlap, or pool
// top makes describing the objects and writing the record fail, and a
// generation's objects are where their rows say.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>
#include <functional>
#include <string>

using namespace inputgen_gpu;

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

// One thread whose arguments hold pointers to A, then B, each 64 bytes, with
// a value read at the start of each.
static Factory launch() {
  auto G = createGenerationFactory({1, 1, 64, 4, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *A = loadPointer(Args);
  char *B = loadPointer(Args + 8);
  __ig_pre_load(A, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX);
  __ig_pre_load(B, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending() && objectCount(F) == 3);
  return F;
}

static InputGenGPUObjectPieces *row(Factory &F, uint32_t Object) {
  const InputGenGPUFactoryHeader *H = header(F);
  return reinterpret_cast<InputGenGPUObjectPieces *>(
             F.data() +
             inputgenGPUPieceTableOffset(H->NumGPUThreads, H->MaxObjects)) +
         (Object - 1);
}

// The launch, with Corrupt applied, is not trusted.
static void rejects(const char *Record,
                    const std::function<void(Factory &)> &Corrupt) {
  Factory F = launch();
  Corrupt(F);
  assert(!describeObjects(F));
  assert(writeGenerationRecord(Record, F));
}

int main(int, char **Argv) {
  // Each object takes its first piece from the pool's top, in the order its
  // pointer was first loaded: A right after object zero's 64 bytes, then B.
  Factory F = launch();
  assert(row(F, 1)->First == 4 && row(F, 1)->End == 4 &&
         row(F, 1)->Bases[0] == 4 && row(F, 1)->Bases[1] == 0);
  assert(row(F, 2)->First == 4 && row(F, 2)->End == 4 &&
         row(F, 2)->Bases[0] == 8);
  assert(launchState(F)->PoolTop == 192);
  auto Layout = describeObjects(F);
  assert(Layout && Layout.value().Pieces.size() == 3);
  assert(Layout.value().Pieces[2].size() == 1 &&
         Layout.value().Pieces[2][0].PoolAt == 128 &&
         Layout.value().Pieces[2][0].Bytes == 64);
  assert(!writeGenerationRecord(Argv[1], F));

  // A first capacity of nothing, or past the largest object.
  rejects(Argv[1], [](Factory &F) { row(F, 1)->First = 0; });
  rejects(Argv[1], [](Factory &F) {
    row(F, 1)->First = row(F, 1)->End = 0x10000000;
  });
  // An end below the first capacity, or past the pieces the row has.
  rejects(Argv[1], [](Factory &F) { row(F, 1)->End = 2; });
  rejects(Argv[1], [](Factory &F) { row(F, 1)->End = 8; });
  // A piece inside object zero's reservation, at or past the pool's top, or
  // on another object's piece.
  rejects(Argv[1], [](Factory &F) { row(F, 1)->Bases[0] = 1; });
  rejects(Argv[1], [](Factory &F) { row(F, 2)->Bases[0] = 10; });
  rejects(Argv[1], [](Factory &F) { row(F, 2)->Bases[0] = 6; });
  // A piece past the end, as a skipped piece leaves.
  rejects(Argv[1], [](Factory &F) { row(F, 1)->Bases[2] = 9; });
  // A pool top past the pool, below the reservation, or not a multiple of 16.
  rejects(Argv[1], [](Factory &F) {
    launchState(F)->PoolTop = F.Config.PoolBytes + 16;
  });
  rejects(Argv[1], [](Factory &F) { launchState(F)->PoolTop = 48; });
  rejects(Argv[1], [](Factory &F) { launchState(F)->PoolTop = 200; });
  return 0;
}
