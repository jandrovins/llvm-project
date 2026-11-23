// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test
#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include "../Inputs/tokens.h"
#include <cassert>
#include <cstring>
#include <cstddef>
#include <fstream>
#include <iterator>
using namespace inputgen_gpu;
static uint32_t error(Factory &F) {
  auto R = inspectThreadResults(F);
  assert(R);
  return R.value()[0].ErrorCode;
}
static void *load(void *P, int Size, int Kind = INPUTGEN_GPU_VALUE_INTEGER) {
  return __ig_pre_load(P, 0, Size, Size, Kind, INT64_MIN, INT64_MAX);
}
int main(int, char **V) {
  // Values below are what seed 0 gives thread 0 for each field.
  auto G = createGenerationFactory({1, 1, 128, 4, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *A = (char *)__ig_prepare_thread(F.data(), 64);
  void *P = *(void **)load(A, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(P == *(void **)load(A, 8, INPUTGEN_GPU_VALUE_POINTER));
  void *Q = *(void **)load(A + 8, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(P != Q);
  assert(*(uint32_t *)load((char *)Q + 8, 4) == 4);
  assert(*(uint8_t *)load(A + 16, 1) == 5);
  assert(*(uint16_t *)load(A + 18, 2) == 7);
  assert(*(uint32_t *)load(A + 20, 4) == 3);
  assert(*(uint64_t *)load(A + 24, 8) == 11);
  assert(*(float *)load(A + 32, 4, INPUTGEN_GPU_VALUE_FLOAT) == -14.8125f);
  assert(*(double *)load(A + 40, 8, INPUTGEN_GPU_VALUE_DOUBLE) == 13.875);
  // Repeated overwrites must preserve the first input, including partial writes.
  *(uint16_t *)__ig_pre_store(A+20, 0, 2, 2, 1) = 17;
  *(uint32_t *)__ig_pre_store(A+20, 0, 4, 4, 1) = 23;
  *(uint32_t *)__ig_pre_store(A+48, 0, 4, 4, 1) = 77;
  assert(*(uint32_t *)load(A+48, 4) == 77);
  int External = 31;
  assert(load(&External, 4) == &External && External == 31);
  // A successful callback gives the token's real address, whatever the address
  // space.
  assert(__ig_pre_load(A, 1, 4, 4, 1, INT64_MIN, INT64_MAX) ==
         realAddress(A));
  assert(!error(F));
  assert(!writeGenerationRecord(V[1], F));
  auto R = createReplayFactory(V[1]); assert(R);
  Factory Replay = std::move(R).value();
  A = (char *)__ig_prepare_thread(Replay.data(), 64);
  assert(*(uint32_t *)load(A + 20, 4) == 3);
  // Write-before-read bytes are recorded with 0 as their initial value, which a
  // read before the write reads. A byte nobody touched is missing on replay: a
  // failed callback gives back its argument, and the bytes stay zero.
  assert(*(uint32_t *)load(A + 48, 4) == 0 && !__ig_error_pending());
  void *Scratch = load(A+52, 4);
  assert(Scratch == A + 52);
  // Object 0 starts the replay's pool, after the table of its 3 objects.
  char *Data0 = (char *)Replay.data() + inputgenGPUPoolOffset(1, 3);
  assert(*(uint32_t *)(Data0 + 52) == 0);
  assert(error(Replay) == 4 && __ig_error_pending());
  load(A+1, 4); // A later alignment error must not replace REPLAY.
  assert(error(Replay) == 4);
  auto Missing = createReplayFactory(V[1]); assert(Missing);
  Factory M = std::move(Missing).value();
  A = (char *)__ig_prepare_thread(M.data(), 64);
  load(A+56, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(error(M) == 4);
  auto Mismatch = createReplayFactory(V[1]); assert(Mismatch);
  Factory MM = std::move(Mismatch).value();
  assert(!__ig_prepare_thread(MM.data(), 56) && error(MM) == 1);
  // The first error of a launch wins, so each case starts a new one.
  auto Fresh = [] {
    auto New = createGenerationFactory({1, 1, 128, 4, /*Seed=*/0});
    assert(New);
    return std::move(New).value();
  };
  F = Fresh();
  A = (char *)__ig_prepare_thread(F.data(), 64);
  load(A, 4, 99); assert(error(F) == 5);
  F = Fresh();
  A = (char *)__ig_prepare_thread(F.data(), 64);
  load(A+1, 4); assert(error(F) == 3);
  F = Fresh();
  A = (char *)__ig_prepare_thread(F.data(), 64);
  for (int I=0; I<4; ++I) load(A+I*8, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(error(F) == 2);
  // Reject foreign magic, old versions, truncation, and trailing bytes.
  std::ifstream In(V[1], std::ios::binary);
  std::string Bytes((std::istreambuf_iterator<char>(In)), {});
  auto reject = [&](std::string B) {
    std::string Name = std::string(V[1])+".bad";
    { std::ofstream Out(Name, std::ios::binary); Out.write(B.data(), B.size()); }
    assert(!createReplayFactory(Name));
  };
  auto Bad = Bytes; Bad[0] ^= 1; reject(Bad);
  Bad = Bytes; Bad[offsetof(InputGenGPUInputFileHeader, Version)] = 4; reject(Bad);
  reject(Bytes.substr(0, Bytes.size()-1));
  reject(Bytes + "x");
  // A relation's nonzero target offset must survive disk reconstruction.
  Bad = Bytes;
  uint32_t Offset = 8;
  const size_t LastRelation = sizeof(InputGenGPUInputFileHeader) +
                              sizeof(InputGenGPUFactoryPointerRelation);
  std::memcpy(&Bad[LastRelation+12], &Offset, sizeof(Offset));
  { std::ofstream Out(std::string(V[1])+".offset", std::ios::binary);
    Out.write(Bad.data(), Bad.size()); }
  auto Shifted = createReplayFactory(std::string(V[1])+".offset");
  assert(Shifted);
  Factory S = std::move(Shifted).value();
  A = (char *)__ig_prepare_thread(S.data(), 64);
  Q = *(void **)load(A+8, 8, INPUTGEN_GPU_VALUE_POINTER);
  assert(*(uint32_t *)load(Q, 4) == 4 && !error(S));
  // Out-of-range relation targets and field offsets are rejected at the API.
  Bad = Bytes; Offset = 129;
  std::memcpy(&Bad[LastRelation+12], &Offset, 4); reject(Bad);
  Bad = Bytes; Offset = 99;
  std::memcpy(&Bad[LastRelation+8], &Offset, 4); reject(Bad);
  Bad = Bytes; Offset = 64;
  std::memcpy(&Bad[LastRelation+4], &Offset, 4); reject(Bad);
  assert(!createGenerationFactory({0,1,128,4}));
  assert(!createGenerationFactory({1,1,7,4}));
  assert(!createGenerationFactory({1,1,128,0}));
}
