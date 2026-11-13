// Reordering disjoint scalar reads must not change their values or the record.
// Keep pointer allocation order fixed: fields are identified within logical
// objects. Overlapping reads have separate first-touch semantics.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"
#include <array>
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>

using namespace inputgen_gpu;

constexpr unsigned Fields = 24;
using Values = std::array<uint64_t, Fields>;

static Values readFields(Factory &F, unsigned Step) {
  char *A = static_cast<char *>(__ig_prepare_thread(F.data(), 128));
  assert(A);
  char *P = *static_cast<char **>(__ig_pre_load(
      A, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
  char *Bases[] = {A + 8, P};
  const int Sizes[] = {1, 2, 4, 8, 4, 8};
  const int Kinds[] = {1, 1, 1, 1, 2, 3};
  Values Result{};
  // Both 1 and 5 visit every field, with a different interleaving of objects,
  // widths and kinds. Read every field again after all have been initialized.
  for (unsigned Visit = 0; Visit < 2 * Fields; ++Visit) {
    unsigned I = (Visit * Step) % Fields;
    unsigned Type = I % 6;
    char *Address = Bases[I % 2] + (I / 2) * 8;
    void *Read = __ig_pre_load(Address, 0, Sizes[Type], Sizes[Type],
                               Kinds[Type], INT64_MIN, INT64_MAX);
    uint64_t Bits = 0;
    std::memcpy(&Bits, Read, Sizes[Type]);
    if (Visit < Fields)
      Result[I] = Bits;
    else
      assert(Result[I] == Bits);
    if (Kinds[Type] != INPUTGEN_GPU_VALUE_INTEGER) {
      double Value;
      if (Kinds[Type] == INPUTGEN_GPU_VALUE_FLOAT) {
        float Single;
        std::memcpy(&Single, Read, sizeof(Single));
        Value = Single;
      } else {
        std::memcpy(&Value, Read, sizeof(Value));
      }
      assert(std::isfinite(Value));
      assert(Value >= F.Config.FloatMin && Value <= F.Config.FloatMax);
      assert(double(float(Value)) == Value);
    }
  }
  assert(!__ig_error_pending());
  return Result;
}

static std::string bytes(const std::string &Path) {
  std::ifstream In(Path, std::ios::binary);
  assert(In);
  return std::string(std::istreambuf_iterator<char>(In), {});
}

int main(int, char **Argv) {
  for (uint64_t Seed : {uint64_t(0), uint64_t(7), UINT64_MAX}) {
    for (auto Range : {std::pair<double, double>{-16, 16},
                       {-1048576, -1048576},
                       {1048576, 1048576},
                       {-1048576, 1048576},
                       {-0.15, -0.1}}) {
      FactoryConfig Config{1,   1,  128,         2,           Seed,
                           -64, 63, Range.first, Range.second};
      auto G = createGenerationFactory(Config);
      assert(G);
      Factory First = std::move(G).value();
      Values Expected = readFields(First, 1);
      assert(!writeGenerationRecord(Argv[1], First));

      G = createGenerationFactory(Config);
      assert(G);
      Factory Second = std::move(G).value();
      assert(readFields(Second, 5) == Expected);
      std::string Other = std::string(Argv[1]) + ".other";
      assert(!writeGenerationRecord(Other, Second));
      assert(bytes(Argv[1]) == bytes(Other));

      auto R = createReplayFactory(Argv[1]);
      assert(R);
      Factory Replay = std::move(R).value();
      assert(readFields(Replay, 5) == Expected);
    }
  }
}
