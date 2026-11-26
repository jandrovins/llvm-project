// A replay gives each object the capacity its record holds: the end of its
// last byte the run decided, of any state, so a pointer field counts though it
// is not saved input. In checked replay an unseen byte inside that capacity is
// error 4 and an access past it error 3. And a native replay's by-value
// arguments must each have a record object, by-value, at offset 0, that holds
// the image's whole struct, and the record no by-value argument the image
// lacks (checkNativeByValues).
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>
#include <string>

using namespace inputgen_gpu;

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

static void *loadWord(char *P) {
  return __ig_pre_load(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER, INT64_MIN,
                       INT64_MAX);
}

// The arguments point to A, 64 bytes, which holds a word at 0 and a pointer
// field at 24, to B, read at 0.
static char *program(Factory &F) {
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  char *A = loadPointer(Args);
  loadWord(A);
  loadWord(loadPointer(A + 24));
  return A;
}

static void checkCapacities(const char *Record) {
  auto G = createGenerationFactory({1, 1, 64, 3, /*Seed=*/0});
  assert(G);
  Factory Generated = std::move(G).value();
  program(Generated);
  assert(!__ig_error_pending());
  // The digests cover each object's recorded capacity in generation too.
  auto Generation = describeObjects(Generated);
  assert(Generation && Generation.value().Spans.size() == 3 &&
         Generation.value().Spans[0] == 8 && Generation.value().Spans[1] == 32 &&
         Generation.value().Spans[2] == 16);
  assert(!writeGenerationRecord(Record, Generated));

  // A's pointer field reaches 32, past its saved input's extent, 16; B's word
  // makes it 16, the least.
  auto R = createReplayFactory(Record);
  assert(R && R.value().Capacities.size() == 3 &&
         R.value().Capacities[1] == 32 && R.value().Capacities[2] == 16 &&
         header(R.value())->PoolBytes == 16 + 32 + 16);
  auto Replayed = describeObjects(R.value());
  assert(Replayed && Replayed.value().Spans == Generation.value().Spans);
  auto Digests = objectDigests(Generated, Generation.value());
  assert(objectDigests(R.value(), Replayed.value())[1].Digest ==
         Digests[1].Digest);

  // Inside A's capacity, an unseen byte: error 4.
  Factory Replay = std::move(R).value();
  char *A = program(Replay);
  assert(!__ig_error_pending());
  loadWord(A + 8);
  assert(launchError(Replay) == INPUTGEN_GPU_FACTORY_ERROR_REPLAY);

  // Past it: error 3.
  R = createReplayFactory(Record);
  assert(R);
  Replay = std::move(R).value();
  A = program(Replay);
  loadWord(A + 32);
  assert(launchError(Replay) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
}

// An image's by-value table of {argument offset, slot offset, size}.
static std::vector<uint8_t>
table(std::initializer_list<InputGenGPUByValSlot> Slots) {
  std::vector<uint8_t> Bytes(Slots.size() * sizeof(InputGenGPUByValSlot));
  std::memcpy(Bytes.data(), Slots.begin(), Bytes.size());
  return Bytes;
}

static bool fails(const ObjectLayout &Layout, const std::vector<uint8_t> &Table,
                  uint32_t Count, const char *Message) {
  Error Failure = checkNativeByValues(Layout, Table, Count);
  return Failure && Failure.message().find(Message) != std::string::npos;
}

static void checkByValues() {
  // Arguments {a pointer at 0, a 24-byte struct by value at 16}: object 1 the
  // pointer's target, object 2 the struct's, of capacity 32.
  ObjectLayout Layout;
  Layout.ObjectCount = 3;
  Layout.ArgumentBytes = 24;
  Layout.Relations = {{0, 0, 1, 0, INPUTGEN_GPU_VALUE_POINTER},
                      {0, 16, 2, 0, INPUTGEN_GPU_VALUE_BYVAL_POINTER}};
  Layout.Spans = {24, 16, 32};
  auto Struct = table({{16, 0, 24}});
  assert(!checkNativeByValues(Layout, Struct, 1));
  // A record with no by-value argument runs an image with none.
  ObjectLayout Plain = Layout;
  Plain.Relations.pop_back();
  assert(!checkNativeByValues(Plain, {}, 0));

  // The table must hold its count.
  assert(fails(Layout, Struct, 2, "does not hold its 2 entries"));
  // No record object for the argument.
  assert(fails(Plain, Struct, 1,
               "no object for the by-value argument at offset 16"));
  // An object for it, but read as a plain pointer, at another offset of its
  // target, or too small for the struct.
  ObjectLayout Wrong = Layout;
  Wrong.Relations[1].Kind = INPUTGEN_GPU_VALUE_POINTER;
  assert(fails(Wrong, Struct, 1, "is not one of its 24-byte struct"));
  Wrong = Layout;
  Wrong.Relations[1].TargetOffset = 8;
  assert(fails(Wrong, Struct, 1, "is not one of its 24-byte struct"));
  Wrong = Layout;
  Wrong.Spans[2] = 16;
  assert(fails(Wrong, Struct, 1, "is not one of its 24-byte struct"));
  // A by-value argument the image does not take.
  assert(fails(Layout, {}, 0,
               "a by-value argument at offset 16 that the replay image does "
               "not take"));
}

int main(int, char **Argv) {
  checkCapacities(Argv[1]);
  checkByValues();
  return 0;
}
