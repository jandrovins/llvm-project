// The program reaches the factory only through tokens. A token must name live
// data of this thread's slice: past an object's capacity, misaligned, or
// straddling its end is error 3, and an object not reached yet is error 6. An
// untagged address inside the factory (the header, the relation table, a mask
// or input region, another slice) is error 6. Addresses outside the factory
// pass through untouched. A successful callback gives the real address.
// RUN: %inputgen-gpu-cc -std=c11 -I%inputgen-gpu-src -c \
// RUN:   %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.runtime.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include \
// RUN:   -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp \
// RUN:   %s %t.runtime.o -o %t
// RUN: %t
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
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

struct Slice {
  Factory F;
  const InputGenGPUFactoryHeader *Layout;
  InputGenGPUFactorySliceHeader *Header;
  char *Arguments;
  char *Object1;
  char *Object2;
};

static Factory makeFactory() {
  auto G = createGenerationFactory({1, 1, ObjectBytes, 3, /*Seed=*/0});
  assert(G);
  return std::move(G).value();
}

// Prepare the slice as a new launch would find it, and make object 1 live,
// leaving object 2 inactive. A launch's pool starts empty, past each thread's
// object 0.
static void prepare(Slice &S) {
  auto *Header = reinterpret_cast<InputGenGPUFactoryHeader *>(S.F.data());
  std::memset(S.F.data() + inputgenGPUPoolOffset(Header->ObjectsPerThread,
                                                 Header->NumGPUThreads),
              0, 3 * Header->PoolBytes);
  Header->PoolTop = Header->NumGPUThreads * Header->ObjectBytes;
  S.Arguments =
      static_cast<char *>(__ig_prepare_thread(S.F.data(), ArgumentBytes));
  assert(S.Arguments);
  S.Object1 = *static_cast<char **>(__ig_pre_load(
      S.Arguments, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN, INT64_MAX));
  S.Object2 = objectToken(S.Arguments, 2);
  assert(S.Header->Error == 0 && S.Header->ObjectCount == 2);
}

using Callback = void *(*)(void *, int32_t, int64_t, int64_t, int32_t);

// Both callbacks must fault on this address with Error.
static void faults(Slice &S, char *Address, int Size, int Alignment,
                   uint32_t Error = INPUTGEN_GPU_FACTORY_ERROR_ACCESS) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    void *Result = Fn(Address, 0, Size, Alignment, INPUTGEN_GPU_VALUE_INTEGER);
    assert(S.Header->Error == Error);
    assert(__ig_error_pending());
    assert(Result == Address);
  }
}

// Both callbacks must accept this token, giving Expected, its real address.
static void accepts(Slice &S, char *Address, int Size, int Alignment,
                    char *Expected, int32_t AddressSpace = 0) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    void *Result =
        Fn(Address, AddressSpace, Size, Alignment, INPUTGEN_GPU_VALUE_INTEGER);
    assert(S.Header->Error == 0 && !__ig_error_pending());
    assert(Result == Expected);
  }
}

// Both callbacks must accept this access of object 1 past its capacity by
// growing it to Capacity: it moves, keeps its bytes, and the access gets its
// new real address.
static void grows(Slice &S, int64_t Offset, int Size, int Alignment,
                  uint32_t Capacity) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    char *Old = objectData(S.F.data(), 0, 1);
    auto *Row = inputgenGPURelations(S.Header);
    uint32_t OldCapacity = Row->Capacity;
    void *Result = Fn(S.Object1 + Offset, 0, Size, Alignment,
                      INPUTGEN_GPU_VALUE_INTEGER);
    assert(S.Header->Error == 0 && !__ig_error_pending());
    char *New = objectData(S.F.data(), 0, 1);
    assert(New != Old && Result == New + Offset);
    assert(OldCapacity == ObjectBytes && Row->Capacity == Capacity);
  }
}

// Both callbacks must leave this address alone, without reporting anything.
static void passesThrough(Slice &S, char *Address, int32_t AddressSpace = 0) {
  for (Callback Fn : {preLoad, __ig_pre_store}) {
    prepare(S);
    void *Result =
        Fn(Address, AddressSpace, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
    assert(S.Header->Error == 0 && !__ig_error_pending());
    assert(Result == Address);
  }
}

// In a two-thread factory, the factory header and the other thread's slice, by
// their addresses, are error 6 for both callbacks in both modes, and so is the
// other thread's object 0 by its token. On the host the runtime is thread 0.
static void otherSliceAndHeaderFault() {
  auto G = createGenerationFactory({1, 2, ObjectBytes, 3, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  auto *Layout = reinterpret_cast<InputGenGPUFactoryHeader *>(F.data());
  auto *Own = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      F.data() +
      inputgenGPUSliceOffset(Layout->ObjectsPerThread, 0));
  char *Other = reinterpret_cast<char *>(F.data()) +
                inputgenGPUSliceOffset(Layout->ObjectsPerThread, 1);
  // Pool data no object of this thread holds, as the other thread's would be.
  char *OtherData = reinterpret_cast<char *>(F.data()) +
                    inputgenGPUPoolOffset(Layout->ObjectsPerThread,
                                          Layout->NumGPUThreads) +
                    Layout->PoolBytes - 16;
  for (uint32_t Mode : {INPUTGEN_MODE_GENERATE, INPUTGEN_MODE_REPLAY}) {
    for (Callback Fn : {preLoad, __ig_pre_store}) {
      char *OtherToken = objectToken(
          reinterpret_cast<char *>(inputgenGPUEncodePointer(0, 0)),
          Layout->ObjectsPerThread);
      for (char *Address :
           {reinterpret_cast<char *>(F.data()),
            reinterpret_cast<char *>(F.data()) + 8, Other, OtherData,
            OtherToken}) {
        // A clean prepared slice: generation clears it, and a replay
        // preparation then keeps it.
        Layout->Mode = INPUTGEN_MODE_GENERATE;
        assert(__ig_prepare_thread(F.data(), ArgumentBytes));
        Layout->Mode = Mode;
        assert(__ig_prepare_thread(F.data(), ArgumentBytes));
        assert(Own->Error == 0 && !__ig_error_pending());
        void *Result = Fn(Address, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER);
        assert(Result == Address);
        assert(Own->Error == INPUTGEN_GPU_FACTORY_ERROR_POINTER);
      }
    }
  }
}

int main() {
  Slice S{makeFactory()};
  S.Layout = reinterpret_cast<const InputGenGPUFactoryHeader *>(S.F.data());
  S.Header = reinterpret_cast<InputGenGPUFactorySliceHeader *>(
      S.F.data() + inputgenGPUSliceOffset(S.Layout->ObjectsPerThread, 0));
  prepare(S);
  char *Base = reinterpret_cast<char *>(S.Header);

  char *Data0 = objectData(S.F.data(), 0, 0);
  char *Data1 = objectData(S.F.data(), 0, 1);
  const uint32_t Pointer = INPUTGEN_GPU_FACTORY_ERROR_POINTER;

  // Live data, up to the last byte of each object's capacity.
  accepts(S, S.Arguments + 8, 8, 8, Data0 + 8);
  accepts(S, S.Arguments + ArgumentBytes - 8, 8, 8, Data0 + ArgumentBytes - 8);
  accepts(S, S.Object1, 4, 4, Data1);
  accepts(S, S.Object1 + ObjectBytes - 8, 8, 8, Data1 + ObjectBytes - 8);

  // The slice header and relation table, before any object, by address.
  faults(S, Base, 4, 4, Pointer);
  faults(S, Base + 8, 8, 8, Pointer);
  faults(S, Base + sizeof(InputGenGPUFactorySliceHeader), 4, 4, Pointer);
  faults(S, Data0 - 8, 8, 8, Pointer);

  // Object 0 past the argument capacity, and straddling it.
  faults(S, S.Arguments + ArgumentBytes, 4, 4);
  faults(S, S.Arguments + ArgumentBytes - 4, 8, 4);
  faults(S, S.Arguments + ObjectBytes - 8, 8, 8);

  // Object 1 straddling its capacity, and past it, grows: to twice its
  // capacity, or to the access's end rounded up to 16 if that is more.
  grows(S, ObjectBytes - 4, 8, 4, 2 * ObjectBytes);
  grows(S, ObjectBytes, 4, 4, 2 * ObjectBytes);
  grows(S, 2 * ObjectBytes, 4, 4, 2 * ObjectBytes + 16);
  // Before its start is error 3, and so is an access ending past the largest
  // pool, which no pool could hold; one the pool has no room for is error 8.
  faults(S, S.Object1 - 4, 4, 4);
  faults(S, S.Object1 + S.Layout->MaxPoolBytes - 2, 4, 2);
  faults(S, S.Object1 + S.Layout->PoolBytes, 4, 4,
         INPUTGEN_GPU_FACTORY_ERROR_POOL);

  // Past object 0's data; by address, the pool's data, mask and input.
  faults(S, S.Arguments + ObjectBytes, 4, 4);
  faults(S, Data1 + ObjectBytes, 4, 4, Pointer);
  faults(S, Data1 + 2 * ObjectBytes, 4, 4, Pointer);
  faults(S, Data1, 4, 4, Pointer);

  // An object not reached yet, and a token with wrong check bits.
  faults(S, S.Object2, 4, 4, Pointer);
  faults(S, S.Object1 + (1ull << 33), 4, 4, Pointer);

  // A misaligned token inside live data.
  faults(S, S.Arguments + 9, 4, 4);

  // Past the factory passes through; a token is checked whatever address space
  // the access says.
  passesThrough(S, reinterpret_cast<char *>(S.F.data()) + S.F.size());
  accepts(S, S.Arguments, 4, 4, Data0, /*AddressSpace=*/1);

  // A pointer load of the wrong size is error 5. A 32-bit address space does
  // this: its pointers are four bytes, loaded from generic memory.
  prepare(S);
  __ig_pre_load(S.Arguments + 8, 0, 4, 4, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                INT64_MAX);
  assert(S.Header->Error == INPUTGEN_GPU_FACTORY_ERROR_TYPE);

  // Running out of slots is error 2.
  prepare(S);
  __ig_pre_load(S.Arguments + 8, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER, INT64_MIN,
                INT64_MAX);
  assert(S.Header->Error == 0 && S.Header->ObjectCount == 3);
  __ig_pre_load(S.Arguments + 16, 0, 8, 8, INPUTGEN_GPU_VALUE_POINTER,
                INT64_MIN, INT64_MAX);
  assert(S.Header->Error == INPUTGEN_GPU_FACTORY_ERROR_CAPACITY);
  assert(S.Header->ObjectCount == 3);

  otherSliceAndHeaderFault();
  return 0;
}
