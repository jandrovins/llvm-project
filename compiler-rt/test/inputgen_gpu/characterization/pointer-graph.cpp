// Relations identify both the owning object and the field offset. Replay must
// follow those relations even when pointer fields are read in a different order.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iterator>

using namespace inputgen_gpu;

static char *pointer(char *Field) {
  return *static_cast<char **>(
      __ig_pre_load(Field, 0, 8, 8, 4, INT64_MIN, INT64_MAX));
}

static uint32_t read(char *P) {
  return *static_cast<uint32_t *>(
      __ig_pre_load(P, 0, 4, 4, 1, INT64_MIN, INT64_MAX));
}

static void write(char *P, uint32_t V) {
  *static_cast<uint32_t *>(__ig_pre_store(P, 0, 4, 4, 1)) = V;
}

static std::string bytes(const std::string &Path) {
  std::ifstream In(Path, std::ios::binary);
  assert(In);
  return std::string(std::istreambuf_iterator<char>(In), {});
}

static Factory generate(char *Nodes[4]) {
  auto G = createGenerationFactory({1, 1, 64, 5, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *P = pointer(A), *Q = pointer(A + 8);
  char *R = pointer(P + 8), *S = pointer(Q + 8);
  assert(P != Q && P != R && P != S && Q != R && Q != S && R != S);
  assert(pointer(P + 8) == R && pointer(Q + 8) == S);
  // Seed 0 gives R + 4 the value 11 and S + 4 the value 7.
  assert(read(R + 4) == 11 && read(S + 4) == 7);
  write(R + 4, 31);
  assert(read(R + 4) == 31 && read(S + 4) == 7);
  write(S + 4, 47);
  assert(read(R + 4) == 31 && read(S + 4) == 47);
  assert(!__ig_error_pending());
  Nodes[0] = P;
  Nodes[1] = Q;
  Nodes[2] = R;
  Nodes[3] = S;
  return F;
}

int main(int, char **Argv) {
  char *Old[4];
  Factory F = generate(Old);
  assert(!writeGenerationRecord(Argv[1], F));

  auto Replay = createReplayFactory(Argv[1]);
  assert(Replay);
  Factory RF = std::move(Replay).value();
  char *A = static_cast<char *>(__ig_prepare_thread(RF.data(), 16));
  // Visit the second branch first. The factory remains live, so none of its
  // old pointer values may be reused as an address in the new factory.
  char *NewQ = pointer(A + 8), *NewS = pointer(NewQ + 8);
  char *NewP = pointer(A), *NewR = pointer(NewP + 8);
  assert(NewP != Old[0] && NewQ != Old[1] && NewR != Old[2] && NewS != Old[3]);
  assert(NewP != NewQ && NewR != NewS);
  assert(pointer(NewP + 8) == NewR && pointer(NewQ + 8) == NewS);
  assert(read(NewS + 4) == 7 && read(NewR + 4) == 11);
  write(NewR + 4, 61);
  assert(read(NewR + 4) == 61 && read(NewS + 4) == 7);
  write(NewS + 4, 73);
  assert(read(NewR + 4) == 61 && read(NewS + 4) == 73);
  assert(!__ig_error_pending());
  // Independent generations have different addresses and identical records.
  char *Other[4];
  Factory Second = generate(Other);
  std::string Again = std::string(Argv[1]) + ".again";
  assert(!writeGenerationRecord(Again, Second));
  assert(bytes(Argv[1]) == bytes(Again));
}
