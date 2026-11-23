// Global (AS1) accesses and pointers. The pass gives the callbacks the generic
// address of a global access, so the address alone decides what is checked: a
// global access past an object's end is error 9, asking for larger objects,
// and one before its start is error 3, as a generic access is. A pointer field loaded as a
// global pointer (value kind 5) gets its object on first touch, in both modes,
// written in the global form, which on the host is the address itself; the
// field then holds that pointer for any later load.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <cstdint>
#include <string>

using namespace inputgen_gpu;

static const unsigned ObjectBytes = 64;

static char *loadPointer(char *Field, int32_t Kind) {
  void *Checked = __ig_pre_load(Field, 1, 8, 8, Kind, INT64_MIN, INT64_MAX);
  return __ig_error_pending() ? nullptr : *static_cast<char **>(Checked);
}

// Runs the program on a prepared factory; the same in both modes.
static void program(Factory &F) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  assert(A);
  char *Object1 = objectToken(A, 1), *Object2 = objectToken(A, 2);
  // Two global pointer fields, each its own object, as tokens, which have no
  // global form; a generic load of the first afterwards reads what the first
  // touch wrote.
  assert(loadPointer(A, INPUTGEN_GPU_VALUE_GLOBAL_POINTER) == Object1);
  assert(loadPointer(A + 8, INPUTGEN_GPU_VALUE_GLOBAL_POINTER) == Object2);
  assert(loadPointer(A, INPUTGEN_GPU_VALUE_POINTER) == Object1);
  // A global scalar read of the first object is generated input as usual.
  __ig_pre_load(Object1, 1, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                INT64_MAX);
  assert(!__ig_error_pending());
}

int main(int, char **Argv) {
  const std::string Path = Argv[1];
  FactoryConfig Config;
  Config.ObjectBytes = ObjectBytes;
  Config.MaxObjects = 3;

  auto G = createGenerationFactory(Config);
  assert(G);
  Factory F = std::move(G).value();
  program(F);
  assert(!writeGenerationRecord(Path, F));

  auto R = createReplayFactory(Path);
  assert(R);
  Factory Replay = std::move(R).value();
  program(Replay);

  // A global access past an object's end is error 9, recording the end it
  // needs, and one before its start is error 3, as for a generic access.
  for (bool Past : {true, false}) {
    G = createGenerationFactory(Config);
    assert(G);
    F = std::move(G).value();
    char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
    char *Object1 = loadPointer(A, INPUTGEN_GPU_VALUE_GLOBAL_POINTER);
    __ig_pre_load(Past ? Object1 + ObjectBytes : Object1 - 4, 1, 4, 4,
                  INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN, INT64_MAX);
    auto Results = inspectThreadResults(F);
    assert(Results && Results.value()[0].ErrorCode ==
                          (Past ? INPUTGEN_GPU_FACTORY_ERROR_OBJECT
                                : INPUTGEN_GPU_FACTORY_ERROR_ACCESS));
    assert(!Past || neededObjectBytes(F) == ObjectBytes + 4);
  }
  return 0;
}
