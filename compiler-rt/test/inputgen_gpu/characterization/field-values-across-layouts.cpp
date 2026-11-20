// The seed, logical object and field offset determine scalar input. Changing
// the storage available to the same program must give it the same values.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <array>
#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static std::array<int32_t, 8> fields(uint64_t ObjectBytes, uint32_t Slots) {
  auto Factory = createGenerationFactory({1, 1, ObjectBytes, Slots, 37});
  assert(Factory);
  auto *Args =
      static_cast<char *>(__ig_prepare_thread(Factory.value().data(), 16));
  assert(Args);
  std::array<int32_t, 8> Values;
  for (unsigned Object = 0; Object < 2; ++Object) {
    void *Field = __ig_pre_load(
        Args + Object * sizeof(char *), 0, sizeof(char *), alignof(char *),
        INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX);
    assert(!__ig_error_pending());
    char *Target;
    std::memcpy(&Target, Field, sizeof(Target));
    for (unsigned Index = 0; Index < 4; ++Index) {
      void *Data =
          __ig_pre_load(Target + 4 * Index, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER,
                        INT64_MIN, INT64_MAX);
      assert(!__ig_error_pending());
      std::memcpy(&Values[4 * Object + Index], Data, sizeof(int32_t));
    }
  }
  return Values;
}

int main() {
  const auto Expected = fields(16, 3);
  assert(fields(256, 3) == Expected);
  assert(fields(16, 7) == Expected);
}
