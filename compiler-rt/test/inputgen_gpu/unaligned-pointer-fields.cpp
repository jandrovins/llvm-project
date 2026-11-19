// A pointer field may be at any offset, as in a packed struct: the pass then
// gives the callback the load's alignment, 1, and the runtime must write the
// field's address without assuming more. The alignment sanitizer traps on a
// store that does. Both pointer kinds, in generate and in replay of the
// generated record.
// RUN: %inputgen-gpu-cc -std=c11 -fsanitize=alignment -fsanitize-trap=alignment -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <cstring>

using namespace inputgen_gpu;

// The pointer a load of size 8 and alignment 1 reads from Field.
static char *loadUnaligned(char *Field, int32_t Kind) {
  void *Checked = __ig_pre_load(Field, 0, 8, 1, Kind, INT64_MIN, INT64_MAX);
  assert(!__ig_error_pending());
  char *Value;
  std::memcpy(&Value, Checked, 8);
  return Value;
}

// struct __attribute__((packed)) { char C; int *P; char D; long *Q; } as the
// argument object's target: P is at offset 1 and Q at offset 10.
static void program(Factory &F) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(A);
  char *Node = *static_cast<char **>(__ig_pre_load(
      A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
  // Tokens, in either pointer kind: a token has no global form.
  assert(Node == objectToken(A, 1));
  assert(loadUnaligned(Node + 1, INPUTGEN_GPU_VALUE_POINTER) ==
         objectToken(A, 2));
  assert(loadUnaligned(Node + 10, INPUTGEN_GPU_VALUE_GLOBAL_POINTER) ==
         objectToken(A, 3));
  // The fields now hold what was written, and their neighbours are untouched.
  assert(loadUnaligned(Node + 1, INPUTGEN_GPU_VALUE_POINTER) ==
         objectToken(A, 2));
  char *Data = objectData(F.data(), 4, 64, 0, 1);
  assert(Data[0] == 0 && Data[9] == 0 && Data[18] == 0);
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 1, 64, 4});
  assert(G);
  Factory Generated = std::move(G).value();
  program(Generated);
  assert(!writeGenerationRecord(Argv[1], Generated));

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  program(R.value());
  auto Results = inspectThreadResults(R.value());
  assert(Results && Results.value()[0].ErrorCode == 0);
}
