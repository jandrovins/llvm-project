// Pointer accesses to ordinary memory must preserve the program's addresses,
// including null and interior pointers, without consuming factory objects.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <cassert>
#include <fstream>
#include <iterator>
#include <memory>

using namespace inputgen_gpu;

static int GlobalValues[] = {31, 47};
static int *GlobalPointer = GlobalValues + 1;

static int *load(int **Field) {
  void *Address =
      __ig_pre_load(Field, 0, sizeof(*Field), alignof(int *),
                    INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX);
  assert(Address == Field);
  return *static_cast<int **>(Address);
}

static void store(int **Field, int *Value) {
  void *Address = __ig_pre_store(Field, 0, sizeof(*Field), alignof(int *),
                                 INPUTGEN_GPU_VALUE_POINTER);
  assert(Address == Field);
  *static_cast<int **>(Address) = Value;
}

static void trace(Factory &F) {
  assert(__ig_prepare_thread(F.data(), 8));
  int LocalValues[] = {17, 23};
  int *LocalPointer = LocalValues + 1;
  auto HeapPointer = std::make_unique<int *>(GlobalValues + 1);
  for (int **Field : {&LocalPointer, &GlobalPointer, HeapPointer.get()}) {
    int *Original = *Field;
    assert(load(Field) == Original && *load(Field) == *Original);
    store(Field, nullptr);
    assert(load(Field) == nullptr);
    store(Field, LocalValues + 1);
    assert(load(Field) == LocalValues + 1 && *load(Field) == 23);
    store(Field, Original);
    assert(load(Field) == Original);
    assert(!__ig_error_pending());
  }
  auto Results = inspectThreadResults(F);
  assert(Results && Results.value()[0].ErrorCode == 0);
}

static std::string bytes(const std::string &Path) {
  std::ifstream In(Path, std::ios::binary);
  assert(In);
  return std::string(std::istreambuf_iterator<char>(In), {});
}

int main(int, char **Argv) {
  // Object zero already fills the capacity. Any spurious relation allocation
  // for an ordinary pointer field would fail here.
  auto G = createGenerationFactory({1, 1, 64, 1});
  assert(G);
  Factory F = std::move(G).value();
  assert(__ig_prepare_thread(F.data(), 8));
  std::string Empty = std::string(Argv[1]) + ".empty";
  assert(!writeGenerationRecord(Empty, F));
  trace(F);
  assert(!writeGenerationRecord(Argv[1], F));
  assert(bytes(Empty) == bytes(Argv[1]));

  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  trace(Replay);
}
