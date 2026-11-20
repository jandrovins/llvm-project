// The value kinds are plain numbers on both sides of the pass/runtime contract:
// the pass hard-codes them, because LLVM cannot include this header. This test
// pins the runtime's numbers. llvm/test/Instrumentation/InputGenGPU/
// inputgen_gpu_value_kinds.ll pins the pass's: change both tests together or
// neither, or the callbacks misread every access of the kind that differs.
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-src -fsyntax-only %s
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu_runtime_internal.h"
#include <cstddef>

static_assert(INPUTGEN_GPU_VALUE_INTEGER == 1, "pass: integer, kind 1");
static_assert(INPUTGEN_GPU_VALUE_FLOAT == 2, "pass: float, kind 2");
static_assert(INPUTGEN_GPU_VALUE_DOUBLE == 3, "pass: double, kind 3");
static_assert(INPUTGEN_GPU_VALUE_POINTER == 4, "pass: pointer, kind 4");
static_assert(INPUTGEN_GPU_VALUE_GLOBAL_POINTER == 5,
              "pass: global (AS1) pointer, kind 5");
static_assert(INPUTGEN_GPU_VALUE_HALF == 6, "pass: half, kind 6");
static_assert(INPUTGEN_GPU_VALUE_INTEGER128 == 7,
              "pass: 128-bit integer, kind 7");
static_assert(INPUTGEN_GPU_VALUE_ASCENDING == 0x100,
              "pass: ascending flag, added to the integer kind (257)");
static_assert(INPUTGEN_GPU_VALUE_EXACT_HINT == 0x200,
              "pass: exact-hint flag, added to the integer kind (513)");

// A relation records which of the two pointer kinds its field was first read
// as, so records hold these numbers: changing one also changes the format.
static_assert(sizeof(InputGenGPUFactoryPointerRelation) == 32 &&
                  offsetof(InputGenGPUFactoryPointerRelation, ValueKind) == 16 &&
                  sizeof(InputGenGPUFactoryPointerRelation::ValueKind) == 4,
              "record: a table row is eight 32-bit words, its kind the fifth");

int main() {}
