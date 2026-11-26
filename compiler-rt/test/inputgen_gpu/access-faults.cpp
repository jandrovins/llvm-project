// The program reaches the factory only through tokens. A token must name live
// data of an object of the launch: misaligned, before an object, or past
// object 0's arguments is error 3; past another object's capacity grows it;
// an object not reached yet is error 6. An untagged
// address inside the factory (the header, the launch state, a result slot, the
// object table, a mask or input region) is error 6. Addresses outside the
// factory pass through untouched. A successful callback gives the real
// address.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c \
// RUN:   %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.runtime.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include \
// RUN:   -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp \
// RUN:   %s %t.runtime.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "Inputs/tokens.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>
#include <cstdint>

using namespace inputgen_gpu;

// __ig_pre_load with no hint, so it has __ig_pre_store's type.
static void *preLoad(void *P, int32_t AS, int64_t Size, int64_t Align,
                     int32_t Kind) {
  return __ig_pre_load(P, AS, Size, Align, Kind, INT64_MIN, INT64_MAX);
}

static constexpr uint64_t ObjectBytes = 128;
static constexpr uint64_t ArgumentBytes = 64;

struct Launch {
  Factory F;
  char *Arguments;
  char *Object1;
  char *Object2;
};

static Factory makeFactory(uint64_t PoolBytes = 0) {
  FactoryConfig Config{1, 1, ObjectBytes, 3, /*Seed=*/0};
  Config.PoolBytes = PoolBytes;
  auto G = createGenerationFactory(Config);
  assert(G);
  return std::move(G).value();
}

// A new launch, with object 1 live and object 2 not reached yet. The first
// error of a launch wins, so every case starts a new one.
static void prepare(Launch &S, uint64_t PoolBytes = 0) {
  S.F = makeFactory(PoolBytes);
  S.Arguments =
      static_cast<char *>(__ig_prepare_thread(S.F.data(), ArgumentBytes));
  assert(S.Arguments);
  S.Object1 = *static_cast<char **>(__ig_pre_load(
      S.Arguments, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
  S.Object2 = objectToken(S.Arguments, 2);
  assert(launchError(S.F) == 0 && objectCount(S.F) == 2);
}

using Callback = void *(*)(void *, int32_t, int64_t, int64_t, int32_t);

// Where an address of a new launch's factory is, given its offset.
using Where = char *(*)(Launch &);

// Both callbacks must fault on the address At gives in a new launch with
// Error.
template <class At>
static void faults(Launch &S, At Address, int Size, int Alignment,
                   uint32_t Error = INPUTGEN_GPU_FACTORY_ERROR_ACCESS) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    char *P = Address(S);
    void *Result = Fn(P, 0, Size, Alignment, INPUTGEN_GPU_VALUE_INTEGER);
    assert(launchError(S.F) == Error);
    assert(__ig_error_pending());
    assert(Result == P);
  }
}

// Both callbacks must accept this token, giving its real address.
template <class At, class Real>
static void accepts(Launch &S, At Address, int Size, int Alignment,
                    Real Expected, int32_t AddressSpace = 0) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    void *Result = Fn(Address(S), AddressSpace, Size, Alignment,
                      INPUTGEN_GPU_VALUE_INTEGER);
    assert(launchError(S.F) == 0 && !__ig_error_pending());
    assert(Result == Expected(S));
  }
}

// Both callbacks must grow object 1 for an access past its capacity, giving
// the address of its bytes in the new pieces, recording the end it needed,
// rounded up to 16, without moving the object's first piece.
static void grows(Launch &S, int64_t Offset, int Size, int Alignment) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    char *Before = objectData(S.F.data(), 0, 1);
    void *Result =
        Fn(S.Object1 + Offset, 0, Size, Alignment, INPUTGEN_GPU_VALUE_INTEGER);
    assert(launchError(S.F) == 0 && !__ig_error_pending());
    assert(neededObjectBytes(S.F) == ((uint64_t(Offset + Size) + 15) & ~15ull));
    assert(objectData(S.F.data(), 0, 1) == Before);
    assert(Result == objectData(S.F.data(), 0, 1, Offset));
  }
}

// Both callbacks must leave this address alone, without reporting anything.
template <class At>
static void passesThrough(Launch &S, At Address, int32_t AddressSpace = 0) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    char *P = Address(S);
    void *Result = Fn(P, AddressSpace, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
    assert(launchError(S.F) == 0 && !__ig_error_pending());
    assert(Result == P);
  }
}

// In a two-thread factory, the factory's own structures, by their addresses,
// and a token of an object id no relation gave, are error 6 for both
// callbacks in both modes. Thread 1 shares thread 0's objects.
static void structuresFault() {
  for (uint32_t Mode : {INPUTGEN_MODE_GENERATE, INPUTGEN_MODE_REPLAY}) {
    for (Callback Fn : {preLoad, __ig_pre_store}) {
      for (int Which = 0; Which < 6; ++Which) {
        auto G = createGenerationFactory({1, 2, ObjectBytes, 3, /*Seed=*/0});
        assert(G);
        Factory F = std::move(G).value();
        auto *Layout = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
        char *Base = reinterpret_cast<char *>(F.data());
        char *Addresses[] = {
            Base, Base + 8,
            Base + inputgenGPULaunchStateOffset(),
            Base + inputgenGPUResultOffset(1),
            Base + inputgenGPUTableOffset(2),
            objectToken(
                reinterpret_cast<char *>(inputgenGPUEncodePointer(0, 0)),
                Layout->MaxObjects)};
        Layout->Mode = Mode;
        assert(__ig_prepare_thread(F.data(), ArgumentBytes));
        assert(launchError(F) == 0 && !__ig_error_pending());
        void *Result =
            Fn(Addresses[Which], 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
        assert(Result == Addresses[Which]);
        assert(launchError(F) == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
      }
    }
  }
}

int main() {
  Launch S{makeFactory()};
  const uint32_t Pointer = INPUTGEN_GPU_FACTORY_ERROR_POINTER;
  auto Arguments = [](uint64_t Offset) {
    return [Offset](Launch &S) { return S.Arguments + Offset; };
  };
  auto Object1 = [](int64_t Offset) {
    return [Offset](Launch &S) { return S.Object1 + Offset; };
  };
  auto Data = [](uint32_t Object, uint64_t Offset) {
    return [Object, Offset](Launch &S) {
      return objectData(S.F.data(), 0, Object) + Offset;
    };
  };

  // Live data, up to the last byte of each object's capacity.
  accepts(S, Arguments(8), 8, 8, Data(0, 8));
  accepts(S, Arguments(ArgumentBytes - 8), 8, 8, Data(0, ArgumentBytes - 8));
  accepts(S, Object1(0), 4, 4, Data(1, 0));
  accepts(S, Object1(ObjectBytes - 8), 8, 8, Data(1, ObjectBytes - 8));

  // The launch's own structures before any object, by address.
  faults(S, [](Launch &S) { return reinterpret_cast<char *>(S.F.data()); }, 4,
         4, Pointer);
  faults(S,
         [](Launch &S) {
           return reinterpret_cast<char *>(S.F.data()) +
                  inputgenGPULaunchStateOffset();
         },
         8, 8, Pointer);
  faults(S, Data(0, 0), 4, 4, Pointer);

  // Object 0 past the argument capacity, and straddling it.
  faults(S, Arguments(ArgumentBytes), 4, 4);
  faults(S, Arguments(ArgumentBytes - 4), 8, 4);
  faults(S, Arguments(ObjectBytes - 8), 8, 8);

  // Object 1 straddling its capacity, and past it, grows it.
  grows(S, ObjectBytes - 4, 8, 4);
  grows(S, ObjectBytes, 4, 4);
  grows(S, 2 * ObjectBytes, 4, 4);
  // Before its start is error 3, and so is an access ending past the largest
  // pool, which no object could hold.
  faults(S, Object1(-4), 4, 4);
  faults(S, [](Launch &S) {
    return S.Object1 + header(S.F)->MaxPoolBytes - 2;
  }, 4, 2);

  // By address, object 1's data, mask and input.
  faults(S, Data(1, 0), 4, 4, Pointer);
  faults(S, Data(1, header(S.F)->PoolBytes), 4, 4, Pointer);
  faults(S, Data(1, 2 * header(S.F)->PoolBytes), 4, 4, Pointer);

  // An object not reached yet, and a token with wrong check bits.
  faults(S, [](Launch &S) { return S.Object2; }, 4, 4, Pointer);
  faults(S, Object1(int64_t(1) << 33), 4, 4, Pointer);

  // A misaligned token inside live data.
  faults(S, Arguments(9), 4, 4);

  // Past the factory passes through; a token is checked whatever address space
  // the access says.
  passesThrough(S, [](Launch &S) {
    return reinterpret_cast<char *>(S.F.data()) + S.F.size();
  });
  accepts(S, Arguments(0), 4, 4, Data(0, 0), /*AddressSpace=*/1);

  // A pointer load of the wrong size is error 5. A 32-bit address space does
  // this: its pointers are four bytes, loaded from generic memory.
  prepare(S);
  __ig_pre_load(S.Arguments + 8, 0, 4, 4, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                INT64_MAX);
  assert(launchError(S.F) == INPUTGEN_GPU_FACTORY_ERROR_TYPE);

  // Running out of object ids is error 2.
  prepare(S);
  __ig_pre_load(S.Arguments + 8, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                INT64_MAX);
  assert(launchError(S.F) == 0 && objectCount(S.F) == 3);
  __ig_pre_load(S.Arguments + 16, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER,
                INT64_MIN, INT64_MAX);
  assert(launchError(S.F) == INPUTGEN_GPU_FACTORY_ERROR_CAPACITY);
  assert(objectCount(S.F) == 3);

  // A pool with room for object 0 and object 1 only: the next object is error
  // 8.
  prepare(S, 2 * ObjectBytes);
  __ig_pre_load(S.Arguments + 8, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                INT64_MAX);
  assert(launchError(S.F) == INPUTGEN_GPU_FACTORY_ERROR_POOL);
  assert(objectCount(S.F) == 2);

  structuresFault();
  return 0;
}
