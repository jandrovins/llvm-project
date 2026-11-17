// Input globals are generated on the host from the layout the pass emits. Each
// element is drawn like an unhinted scalar of its kind and width, from the
// launch's seed, the global's name and the element's offset, so every thread
// reads the same values, a global's values do not depend on the other globals,
// and an integer element with a !range keeps to it. Pointer elements and bytes
// no run covers are zero. A malformed layout is rejected.
// llvm/test/Instrumentation/InputGenGPU/inputgen_gpu_globals.ll pins the bytes
// the pass emits in this format: change both together.
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

using namespace inputgen_gpu;

static_assert(sizeof(InputGenGPUGlobalLayoutHeader) == 16, "layout header");
static_assert(sizeof(InputGenGPUGlobalLayoutEntry) == 24, "layout entry");
static_assert(sizeof(InputGenGPUGlobalLayoutRun) == 48, "layout run");
static_assert(INPUTGEN_GPU_GLOBAL_LAYOUT_MAGIC == 0x4C47474Cu, "magic");
static_assert(INPUTGEN_GPU_GLOBAL_LAYOUT_VERSION == 1, "version");

namespace {

struct RunSpec {
  uint64_t Offset, Stride;
  uint32_t Count, Kind, Size;
  int64_t RangeMin = INT64_MIN, RangeMax = INT64_MAX;
};

struct GlobalSpec {
  std::string Name;
  uint64_t Size;
  uint32_t AddressSpace;
  std::vector<RunSpec> Runs;
};

template <class T> void append(std::vector<uint8_t> &Bytes, const T &Value) {
  const uint8_t *P = reinterpret_cast<const uint8_t *>(&Value);
  Bytes.insert(Bytes.end(), P, P + sizeof(T));
}

std::vector<uint8_t> layout(const std::vector<GlobalSpec> &Globals) {
  std::vector<uint8_t> Bytes;
  InputGenGPUGlobalLayoutHeader Header = {INPUTGEN_GPU_GLOBAL_LAYOUT_MAGIC,
                                          INPUTGEN_GPU_GLOBAL_LAYOUT_VERSION,
                                          uint32_t(Globals.size()), 0};
  append(Bytes, Header);
  for (const GlobalSpec &G : Globals) {
    InputGenGPUGlobalLayoutEntry Entry = {G.Size, uint32_t(G.Name.size()),
                                          G.AddressSpace,
                                          uint32_t(G.Runs.size()), 0};
    append(Bytes, Entry);
    Bytes.insert(Bytes.end(), G.Name.begin(), G.Name.end());
    while (Bytes.size() % 8)
      Bytes.push_back(0);
    for (const RunSpec &R : G.Runs) {
      InputGenGPUGlobalLayoutRun Run = {R.Offset,   R.Stride,  R.Count,
                                        R.Kind,     R.Size,    0,
                                        R.RangeMin, R.RangeMax};
      append(Bytes, Run);
    }
  }
  return Bytes;
}

std::vector<InputGlobal> generate(const std::vector<GlobalSpec> &Globals,
                                  const FactoryConfig &Config = {}) {
  auto Result = generateInputGlobals(layout(Globals), Config);
  assert(Result);
  return std::move(Result).value();
}

std::string failure(const std::vector<uint8_t> &Layout,
                    const FactoryConfig &Config = {}) {
  auto Result = generateInputGlobals(Layout, Config);
  assert(!Result);
  return Result.error().message();
}

template <class T> T at(const InputGlobal &G, uint64_t Offset) {
  T Value;
  std::memcpy(&Value, G.Bytes.data() + Offset, sizeof(T));
  return Value;
}

bool isSixteenth(double V, double Min, double Max) {
  return V >= Min && V <= Max && V * 16 == std::floor(V * 16);
}

const uint32_t Int = INPUTGEN_GPU_VALUE_INTEGER;

// int Counts[8]; struct { char C; double D; int *P; } S; with 7 bytes of
// padding after C.
GlobalSpec counts() { return {"Counts", 32, 1, {{0, 4, 8, Int, 4}}}; }
GlobalSpec structure() {
  return {"S",
          24,
          1,
          {{0, 0, 1, Int, 1},
           {8, 0, 1, INPUTGEN_GPU_VALUE_DOUBLE, 8},
           {16, 0, 1, INPUTGEN_GPU_VALUE_POINTER, 8}}};
}

} // namespace

int main() {
  // Integers lie in the range and the width; the same seed gives the same
  // bytes, another seed others.
  {
    auto Globals = generate({counts()});
    assert(Globals.size() == 1 && Globals[0].Name == "Counts" &&
           Globals[0].AddressSpace == 1 && Globals[0].Bytes.size() == 32);
    assert(Globals[0].NameHash == inputgenGPUNameHash("Counts", 6));
    bool Varies = false;
    for (int I = 0; I < 8; ++I) {
      int32_t V = at<int32_t>(Globals[0], I * 4);
      assert(V >= 0 && V <= 16);
      Varies |= V != at<int32_t>(Globals[0], 0);
    }
    assert(Varies);
    assert(generate({counts()})[0].Bytes == Globals[0].Bytes);
    FactoryConfig Other;
    Other.Seed = 7;
    assert(generate({counts()}, Other)[0].Bytes != Globals[0].Bytes);
  }

  // A global's values do not depend on the others or on their order.
  {
    auto Alone = generate({counts()});
    auto Both = generate({structure(), counts()});
    assert(Both[1].Name == "Counts" && Both[1].Bytes == Alone[0].Bytes);
  }

  // Struct fields: a char in the range, a double a multiple of 1/16 in its
  // range, and zero padding and pointer bytes.
  {
    auto S = generate({structure()})[0];
    assert(at<int8_t>(S, 0) >= 0 && at<int8_t>(S, 0) <= 16);
    for (int I = 1; I < 8; ++I)
      assert(S.Bytes[I] == 0);
    assert(isSixteenth(at<double>(S, 8), -16, 16));
    assert(at<uint64_t>(S, 16) == 0);
  }

  // Each kind and width: integers keep to what the width holds, float and
  // half are sixteenths of the range, and an i128 is sign-extended.
  {
    FactoryConfig Config;
    Config.IntMin = -300;
    Config.IntMax = 300;
    Config.FloatMin = -2;
    Config.FloatMax = 2;
    auto G = generate({{"K",
                        64,
                        0,
                        {{0, 1, 4, Int, 1},
                         {4, 2, 2, Int, 2},
                         {8, 8, 1, Int, 8},
                         {16, 4, 2, INPUTGEN_GPU_VALUE_FLOAT, 4},
                         {24, 2, 2, INPUTGEN_GPU_VALUE_HALF, 2},
                         {32, 16, 2, INPUTGEN_GPU_VALUE_INTEGER128, 16}}}},
                      Config)[0];
    for (int I = 0; I < 4; ++I)
      assert(at<int8_t>(G, I) >= -128 && at<int8_t>(G, I) <= 127);
    for (int I = 0; I < 2; ++I)
      assert(at<int16_t>(G, 4 + 2 * I) >= -300 &&
             at<int16_t>(G, 4 + 2 * I) <= 300);
    assert(at<int64_t>(G, 8) >= -300 && at<int64_t>(G, 8) <= 300);
    for (int I = 0; I < 2; ++I)
      assert(isSixteenth(at<float>(G, 16 + 4 * I), -2, 2));
    for (int I = 0; I < 2; ++I) {
      uint16_t H = at<uint16_t>(G, 24 + 2 * I);
      // A finite half within 2 of zero: exponent at most that of 2.
      assert(((H >> 10) & 0x1f) <= 16);
    }
    for (int I = 0; I < 2; ++I) {
      int64_t Low = at<int64_t>(G, 32 + 16 * I);
      uint64_t High = at<uint64_t>(G, 40 + 16 * I);
      assert(Low >= -300 && Low <= 300);
      assert(High == (Low < 0 ? UINT64_MAX : 0));
    }
  }

  // A !range keeps an integer to it: a bool's 0 to 1 within the default range,
  // and its own values when it does not meet the integer range.
  {
    GlobalSpec Flags = {"Flags", 16, 1, {{0, 1, 16, Int, 1, 0, 1}}};
    for (const InputGlobal &G : {generate({Flags})[0], [&] {
                                   FactoryConfig Config;
                                   Config.IntMin = 2;
                                   Config.IntMax = 3;
                                   return generate({Flags}, Config)[0];
                                 }()}) {
      bool Seen[2] = {false, false};
      for (uint8_t B : G.Bytes) {
        assert(B <= 1);
        Seen[B] = true;
      }
      assert(Seen[0] && Seen[1]);
    }
  }

  // Elements of one global with ranges that do not meet, as the pass emits
  // them, one run each: every seed keeps each to its own.
  for (uint64_t Seed = 0; Seed < 32; ++Seed) {
    FactoryConfig Config;
    Config.Seed = Seed;
    auto G = generate(
        {{"Split", 2, 1, {{0, 1, 1, Int, 1, 0, 1}, {1, 1, 1, Int, 1, 4, 5}}}},
        Config)[0];
    assert(G.Bytes[0] <= 1 && G.Bytes[1] >= 4 && G.Bytes[1] <= 5);
  }

  // No value of the range fits a byte: an error naming the global.
  {
    FactoryConfig Config;
    Config.IntMin = 200;
    Config.IntMax = 1000;
    std::string Message =
        failure(layout({{"Narrow", 1, 1, {{0, 0, 1, Int, 1}}}}), Config);
    assert(Message.find("'Narrow'") != std::string::npos);
  }

  // Malformed layouts.
  {
    auto Valid = layout({counts()});
    std::vector<uint8_t> Bytes = Valid;
    Bytes[0] ^= 1;
    failure(Bytes); // magic
    Bytes = Valid;
    Bytes.push_back(0);
    failure(Bytes); // stray byte
    Bytes = Valid;
    Bytes.resize(Bytes.size() - 1);
    failure(Bytes);                                      // truncated run
    failure(layout({{"", 4, 1, {}}}));                   // no name
    failure(layout({{"Z", 0, 1, {}}}));                  // size 0
    failure(layout({{"A3", 4, 3, {}}}));                 // AS3
    failure(layout({{"P", 8, 1, {{4, 0, 1, Int, 8}}}})); // past the end
    failure(layout({{"O", 8, 1, {{0, 0, 1, Int, 4}, {2, 0, 1, Int, 4}}}}));
    failure(layout({{"T", 16, 1, {{0, 2, 2, Int, 4}}}})); // stride < size
    failure(layout({{"W", 8, 1, {{0, 0, 1, Int, 3}}}}));  // no such width
    failure(
        layout({{"F", 4, 1, {{0, 0, 1, INPUTGEN_GPU_VALUE_FLOAT, 4, 0, 1}}}}));
    failure(layout({{"R", 4, 1, {{0, 0, 1, Int, 4, 2, 1}}}})); // empty range
    failure(layout({{"N", 4, 1, {{0, 0, 0, Int, 4}}}}));       // no elements
    failure(layout({{"D", 4, 1, {}}, {"D", 4, 1, {}}}));       // same name
    Bytes = layout({{"X", 4, 1, {}}});
    Bytes[sizeof(InputGenGPUGlobalLayoutHeader) +
          sizeof(InputGenGPUGlobalLayoutEntry) + 3] = 1; // padding not zero
    failure(Bytes);
  }
  return 0;
}
