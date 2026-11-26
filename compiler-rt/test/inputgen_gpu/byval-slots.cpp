// By-value arguments (plan Amendment 1). Object 0 holds a by-value argument's
// pointer, loaded with INPUTGEN_GPU_VALUE_BYVAL_POINTER, whose first touch
// makes a by-value object: its values are drawn in the shared object, the same
// for every thread, while each thread's writes go to its own slot, as a
// by-value parameter's do on the hardware. A thread reads its own writes and,
// elsewhere, the argument's value; a byte one thread writes first is still
// input for another; a pointer member reaches one shared object; bytes that
// entered a slot stay there, so an atomic's write through a load's address
// holds; a memset fills the thread's own slot; a bool and then an int read at
// one offset share its byte; an access
// past the struct is error 3; the record holds only the shared object, and
// checked replay fills the slots from it. A struct larger than the first
// capacity gets an object of its whole size, in one piece, so it never reaches
// another object's bytes; one larger than the largest object is error 3.
// RUN: %inputgen-gpu-cc -std=c11 -D__NVPTX__ -include %S/characterization/Inputs/hardware-ids.h -I%inputgen-gpu-src -c %inputgen-gpu-src/inputgen_gpu_runtime_state.c -o %t.o
// RUN: %inputgen-gpu-cxx -std=c++17 -I%inputgen-gpu-include -I%inputgen-gpu-src %inputgen-gpu-src/host/InputGenGPUCodec.cpp %s %t.o -o %t
// RUN: %t %t.record
// REQUIRES: inputgen-gpu-host-test

#include "inputgen_gpu/InputGenGPUCodec.h"
#include "Inputs/launch.h"
#include "inputgen_gpu_runtime_internal.h"

#include <cassert>
#include <cstring>
#include <vector>

using namespace inputgen_gpu;

static unsigned Thread;
extern "C" unsigned inputgen_test_team() { return 0; }
extern "C" unsigned inputgen_test_thread() { return Thread; }

// struct { int A; int B; int C; int Pad; int *Data; }, the only argument.
static const InputGenGPUByValSlot Table[] = {{0, 0, 24}};

static std::vector<uint8_t> tableBytes() {
  std::vector<uint8_t> Bytes(sizeof(Table));
  std::memcpy(Bytes.data(), Table, sizeof(Table));
  return Bytes;
}

static void withSlots(Factory &F) {
  auto Bytes = byValSlotBytes(tableBytes());
  assert(Bytes && Bytes.value() == 32);
  assert(!addByValSlots(F, Bytes.value()));
  __ig_set_byval_slots(Table, 1);
}

// struct { int *Data; char Pad[56]; int X; char Rest[60]; }: 128 bytes, or
// 2048 with a larger Rest.
static InputGenGPUByValSlot Large[] = {{0, 0, 128}};

static void withLargeSlots(Factory &F, uint32_t Size) {
  Large[0].Size = Size;
  std::vector<uint8_t> Bytes(sizeof(Large));
  std::memcpy(Bytes.data(), Large, sizeof(Large));
  auto SlotBytes = byValSlotBytes(Bytes);
  assert(SlotBytes && SlotBytes.value() == Size);
  assert(!addByValSlots(F, SlotBytes.value()));
  __ig_set_byval_slots(Large, 1);
}

static void *load(char *P, int Size, int Kind = INPUTGEN_GPU_VALUE_INTEGER) {
  return __ig_pre_load(P, 0, Size, Size, Kind, INT64_MIN, INT64_MAX, 0, 0);
}

static int32_t read(char *P) {
  int32_t Value;
  std::memcpy(&Value, load(P, 4), 4);
  return Value;
}

static void write(char *P, int32_t Value) {
  std::memcpy(__ig_pre_store(P, 0, 4, 4, INPUTGEN_GPU_VALUE_INTEGER), &Value,
              4);
}

static char *pointerAt(char *P, int Kind = INPUTGEN_GPU_VALUE_POINTER) {
  return *static_cast<char **>(load(P, 8, Kind));
}

// Thread T's pointer to the struct.
static char *structOf(Factory &F, unsigned T) {
  Thread = T;
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(Args);
  return pointerAt(Args, INPUTGEN_GPU_VALUE_BYVAL_POINTER);
}

// Thread 0's load of the struct's pointer, for a load that fails: what the
// callback gives is not read.
static void touchStruct(Factory &F) {
  Thread = 0;
  char *Args = static_cast<char *>(__ig_prepare_thread(F.data(), 8));
  assert(Args);
  load(Args, 8, INPUTGEN_GPU_VALUE_BYVAL_POINTER);
}

int main(int, char **Argv) {
  auto G = createGenerationFactory({1, 2, 64, 4, /*Seed=*/0});
  assert(G);
  Factory F = std::move(G).value();
  withSlots(F);
  char *S0 = structOf(F, 0);
  char *S1 = structOf(F, 1);
  assert(S0 == S1 && !__ig_error_pending());
  assert(relations(F)[0].ValueKind == INPUTGEN_GPU_VALUE_BYVAL_POINTER);

  // A thread's write is its own; the other still reads the argument's value.
  Thread = 0;
  int32_t A = read(S0);
  write(S0, A + 1);
  assert(read(S0) == A + 1);
  Thread = 1;
  assert(read(S1) == A);

  // Thread 1 writes B before anything reads it; for thread 0 it is input.
  write(S1 + 4, 7);
  assert(read(S1 + 4) == 7);
  Thread = 0;
  int32_t B = read(S0 + 4);
  uint8_t *Shared = objectData(F, 1);
  uint8_t *Mask = Shared + header(F)->PoolBytes;
  int32_t SharedB;
  std::memcpy(&SharedB, Shared + 4, 4);
  assert(SharedB == B && Mask[4] == INPUTGEN_GPU_BYTE_INPUT);
  // The shared object holds only inputs: thread 0's write to A is not in it.
  int32_t SharedA;
  std::memcpy(&SharedA, Shared, 4);
  assert(SharedA == A && Mask[0] == INPUTGEN_GPU_BYTE_INPUT);

  // A thread's memset of its struct, which the runtime writes (__ig_memset),
  // fills its own slot; the other thread still reads the argument's value at
  // C, and the shared object is untouched.
  Thread = 0;
  __ig_memset(S0 + 8, 0, 9, 4, 4, 0);
  assert(!__ig_error_pending() && read(S0 + 8) == 0x09090909);
  Thread = 1;
  int32_t InputC = read(S1 + 8);
  assert(InputC != 0x09090909 && Mask[8] == INPUTGEN_GPU_BYTE_INPUT);
  int32_t SharedC;
  std::memcpy(&SharedC, Shared + 8, 4);
  assert(SharedC == InputC);

  // A write through a load's address, as an atomic makes, stays in the slot.
  int32_t *C = static_cast<int32_t *>(load(S0 + 8, 4));
  *C = 5;
  assert(read(S0 + 8) == 5);

  // The pointer member reaches one shared object for both threads.
  char *D0 = pointerAt(S0 + 16);
  Thread = 1;
  char *D1 = pointerAt(S1 + 16);
  assert(D0 == D1 && objectCount(F) == 3 && !__ig_error_pending());

  // The record holds the shared object; checked replay fills the slots from
  // it, and the threads' writes are not input.
  assert(!writeGenerationRecord(Argv[1], F));
  auto R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Replay = std::move(R).value();
  withSlots(Replay);
  char *R0 = structOf(Replay, 0);
  char *R1 = structOf(Replay, 1);
  Thread = 0;
  assert(read(R0) == A && read(R0 + 4) == B);
  write(R0, 1);
  Thread = 1;
  assert(read(R1) == A && pointerAt(R1 + 16) && !__ig_error_pending());

  // Past the struct's 24 bytes: error 3, which larger objects would not fix.
  Thread = 0;
  load(R0 + 24, 4);
  assert(launchError(Replay) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  G = createGenerationFactory({1, 1, 64, 4, /*Seed=*/0});
  assert(G);
  Factory Past = std::move(G).value();
  withSlots(Past);
  load(structOf(Past, 0) + 24, 4);
  assert(launchError(Past) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  // A struct of 128 bytes with a first capacity of 64: on the argument's
  // first touch its object is the whole struct, one piece of 128, even before
  // the program reads it; the next object starts after it.
  G = createGenerationFactory({1, 1, 64, 4, /*Seed=*/0});
  assert(G);
  Factory Small = std::move(G).value();
  withLargeSlots(Small, 128);
  touchStruct(Small);
  assert(!__ig_error_pending() && objectCount(Small) == 2 &&
         neededObjectBytes(Small) == 0);
  assert(objectData(Small, 1, 127) == objectData(Small, 1) + 127 &&
         launchState(Small)->PoolTop == 64 + 128);

  // No larger objects fit the pool's limit: error 3.
  FactoryConfig Limited{1, 1, 64, 4, /*Seed=*/0};
  Limited.PoolBytes = Limited.MaxPoolBytes = 1024;
  G = createGenerationFactory(Limited);
  assert(G);
  Factory Capped = std::move(G).value();
  withLargeSlots(Capped, 2048);
  touchStruct(Capped);
  assert(launchError(Capped) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  // In objects of 128, the struct's X and its pointer member's object are
  // apart: reading X leaves the pointee unseen, and the pointee's first read
  // draws its own value.
  G = createGenerationFactory({1, 1, 128, 4, /*Seed=*/0});
  assert(G);
  Factory Fits = std::move(G).value();
  withLargeSlots(Fits, 128);
  char *S = structOf(Fits, 0);
  char *D = pointerAt(S);
  int32_t X = read(S + 64);
  uint8_t *Pointee = objectData(Fits, 2);
  uint8_t *PointeeMask = Pointee + header(Fits)->PoolBytes;
  uint8_t *StructMask = objectData(Fits, 1) + header(Fits)->PoolBytes;
  assert(PointeeMask[0] == INPUTGEN_GPU_BYTE_UNSEEN &&
         StructMask[64] == INPUTGEN_GPU_BYTE_INPUT);
  int32_t Data = read(D);
  int32_t SharedX;
  std::memcpy(&SharedX, objectData(Fits, 1) + 64, 4);
  assert(PointeeMask[0] == INPUTGEN_GPU_BYTE_INPUT && SharedX == X &&
         !__ig_error_pending());
  (void)Data;

  // A bool, then an int at the same offset, as a union's members: the int
  // keeps the bool's byte, drawn as 0 or 1, and draws the other three.
  uint8_t Bool = *static_cast<uint8_t *>(
      __ig_pre_load(S + 72, 0, 1, 1,
                    INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_BOOL_BYTES,
                    INT64_MIN, INT64_MAX, 0, 0));
  int32_t Wide = read(S + 72);
  assert(Bool <= 1 && (uint8_t)Wide == Bool && !__ig_error_pending());
  for (int I = 72; I < 76; ++I)
    assert(StructMask[I] == INPUTGEN_GPU_BYTE_INPUT);

  // A replay whose objects are smaller than the image's struct: error 3 on the
  // first access to it.
  assert(!writeGenerationRecord(Argv[1], Fits));
  R = createReplayFactory(Argv[1]);
  assert(R);
  Factory Shrunk = std::move(R).value();
  withLargeSlots(Shrunk, 256);
  load(structOf(Shrunk, 0) + 64, 4);
  assert(launchError(Shrunk) == INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  // A table that is not one.
  assert(!byValSlotBytes(std::vector<uint8_t>(23)));
}
