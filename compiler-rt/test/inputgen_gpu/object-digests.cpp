// Object digests: paths from the arguments in breadth-first order, fields by
// offset; "#<id>" for an object no path reaches, as in a record whose relation
// targets object 0 or the relation's own owner; the 8 bytes of each recorded
// pointer field left out; and what is hashed comes from the layout read before
// a program could overwrite the table.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>

using namespace inputgen_gpu;

static char *loadPointer(char *Field) {
  return *static_cast<char **>(__ig_pre_load(
      Field, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
}

static void store(char *P, uint32_t Value) {
  std::memcpy(__ig_pre_store(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER), &Value,
              4);
}

// Arguments {B at 8, A at 0}; A's field at 16 points to C.
static Factory graph() {
  auto G = createGenerationFactory({1, 1, 64, 4, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 16));
  char *B = loadPointer(Args + 8);
  char *A = loadPointer(Args);
  loadPointer(A + 16);
  store(B, 7);
  assert(!__ig_error_pending() && objectCount(F) == 4);
  return F;
}

int main() {
  Factory F = graph();
  auto Layout = describeObjects(F);
  assert(Layout);
  std::vector<ObjectDigest> Digests = objectDigests(F, Layout.value());
  // Object 1 is B (args+8), object 2 A (args+0), object 3 C (args+0+16):
  // the order follows the paths, not the ids.
  assert(Digests.size() == 4 && Digests[0].Path == "args" &&
         Digests[1].Path == "args+0" && Digests[2].Path == "args+8" &&
         Digests[3].Path == "args+0+16");
  // The arguments hold only two pointer fields, so nothing of them is hashed.
  assert(Digests[0].Digest == 0xcbf29ce484222325ULL);

  // A recorded pointer field's bytes are left out; any other byte counts.
  uint8_t *A = objectData(F, 2);
  uint64_t Before = Digests[1].Digest;
  A[16] ^= 0xff;
  assert(objectDigests(F, Layout.value())[1].Digest == Before);
  A[24] ^= 0xff;
  assert(objectDigests(F, Layout.value())[1].Digest != Before);
  A[24] ^= 0xff;
  A[16] ^= 0xff;

  // The table changing after the layout was read changes nothing hashed.
  relations(F)[0].FieldOffset = 40;
  launchState(F)->ObjectCount = 1;
  std::vector<ObjectDigest> Again = objectDigests(F, Layout.value());
  for (size_t I = 0; I < Digests.size(); ++I)
    assert(Again[I].Path == Digests[I].Path &&
           Again[I].Digest == Digests[I].Digest);
  assert(!describeObjects(F) || describeObjects(F).value().ObjectCount == 1);

  // A relation targeting object 0, or its own owner, leaves its object
  // reached by no path.
  for (uint32_t Target : {0u, 2u}) {
    Factory G = graph();
    InputGenGPUFactoryPointerRelation *Rows = relations(G);
    Rows[2].TargetObject = Target;
    auto Odd = describeObjects(G);
    assert(Odd);
    std::vector<ObjectDigest> Names = objectDigests(G, Odd.value());
    assert(Names.size() == 4 && Names[3].Path == "#3");
  }
}
