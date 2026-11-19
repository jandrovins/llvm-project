// The first touch of a pointer field decides its value, as for scalars: a
// field the program wrote holds what it wrote, and only an unseen field gets
// its object from a relation. Bytes already read as a scalar input, or a field
// only partly written, have no pointer value. Each case runs in generate and
// in replay of the generated record.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <cstring>
#include <string>

using namespace inputgen_gpu;

static char Local[8];

// Each helper accesses memory only when its callback succeeded, as the
// instrumented program does: a failed callback gives back its argument, which
// may be a token.
static char *loadPointer(char *Field) {
  void *Checked =
      __ig_pre_load(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                    INT64_MAX);
  return __ig_error_pending() ? nullptr : *static_cast<char **>(Checked);
}

static void storePointer(char *Field, char *Value) {
  void *Checked = __ig_pre_store(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER);
  if (!__ig_error_pending())
    *static_cast<char **>(Checked) = Value;
}

static uint64_t loadInteger(char *Field) {
  void *Checked = __ig_pre_load(Field, 0, 8, 8, INPUTGEN_GPU_VALUE_INTEGER,
                                INT64_MIN, INT64_MAX);
  return __ig_error_pending() ? 0 : *static_cast<uint64_t *>(Checked);
}

static void storeInteger(char *Field, uint64_t Value, int64_t Size) {
  void *Checked =
      __ig_pre_store(Field, 0, Size, Size, INPUTGEN_GPU_VALUE_INTEGER);
  if (!__ig_error_pending())
    std::memcpy(Checked, &Value, Size);
}

static InputGenGPUFactorySliceHeader *slice(Factory &F) {
  return reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() + inputgenGPUSliceOffset(3, 64, 0));
}

// Runs the program on a prepared factory; the same in both modes.
static void program(Factory &F) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 40));
  // The program holds tokens, so the objects are named by them.
  char *Object1 = objectToken(A, 1), *Object2 = objectToken(A, 2);

  // A store, then a load: the program's pointer, and no relation.
  storePointer(A, Local);
  assert(loadPointer(A) == Local);

  // A load, a store, a load: the relation's object first, then the store.
  assert(loadPointer(A + 8) == Object1);
  storePointer(A + 8, Local + 4);
  assert(loadPointer(A + 8) == Local + 4);

  // An integer store, then a pointer load: the stored bits.
  uint64_t Bits;
  char *Expected = Local + 2;
  std::memcpy(&Bits, &Expected, 8);
  storeInteger(A + 16, Bits, 8);
  assert(loadPointer(A + 16) == Expected);

  // A pointer load, then an integer load: the address's bits, not an input.
  char *Target = loadPointer(A + 24);
  assert(Target == Object2);
  std::memcpy(&Bits, &Target, 8);
  assert(loadInteger(A + 24) == Bits);

  // A pointer store, then an integer load: the stored pointer's bits.
  storePointer(A + 32, Object1 + 8);
  Expected = Object1 + 8;
  std::memcpy(&Bits, &Expected, 8);
  assert(loadInteger(A + 32) == Bits);

  // Copying a pointer between fields: the copy names the same object.
  storePointer(Object1, loadPointer(A + 24));
  assert(loadPointer(Object1) == Object2);

  assert(!__ig_error_pending());
  // Only the two relation loads reserved objects.
  assert(slice(F)->ObjectCount == 3);
}

// A field only partly written, then read as a pointer, is a type error in
// both modes; so is a pointer load of bytes read as an integer input.
static void checkTypeErrors() {
  for (int Case = 0; Case < 2; ++Case) {
    auto G = createGenerationFactory({1, 1, 64, 3, /*Seed=*/0});
    assert(G);
    Factory F = std::move(G).value();
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
    if (Case == 0)
      storeInteger(A, 7, 4);
    else
      loadInteger(A);
    assert(!__ig_error_pending());
    loadPointer(A);
    assert(slice(F)->Error == INPUTGEN_GPU_FACTORY_ERROR_TYPE);
    assert(slice(F)->ObjectCount == 1);
  }
}

int main(int, char **Argv) {
  std::string Path = Argv[1];
  auto G = createGenerationFactory({1, 1, 64, 3, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  program(F);
  assert(!writeGenerationRecord(Path, F));
  auto R = createReplayFactory(Path);
  assert(R);
  F = std::move(R).value();
  program(F);
  checkTypeErrors();
  return 0;
}
