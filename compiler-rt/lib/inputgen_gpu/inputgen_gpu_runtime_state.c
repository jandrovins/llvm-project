//===-- inputgen_gpu_runtime_state.c - InputGen GPU device runtime --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The callbacks the instrumented program calls on the GPU. They give each GPU
// thread its slice of the factory and check every access to it.
//
//===----------------------------------------------------------------------===//

#include "inputgen_gpu_runtime_internal.h"

// Keep the launch-wide context word in AS1, a device-global address space on
// the supported targets, and derive each GPU thread's slice from its hardware
// IDs. User-visible pointers are generic AS0 addresses into the fixed slice.
//
// Every thread stores the factory here before its first callback, and every
// callback loads it, so all accesses are atomic to be free of data races.
// Relaxed ordering is enough: a thread's own store comes first, and every store
// of a launch writes the same value, so a load always sees this launch's
// factory. Nothing else is published through this word.
static __attribute__((address_space(1))) uint64_t FactoryContextBits;

// Map this GPU thread's hardware IDs to its slice, giving NumGPUThreads or more
// when they do not match the factory.
static uint64_t threadIndex(const InputGenGPUFactoryHeader *Factory) {
#if defined(__AMDGCN__)
  uint32_t Team[3] = {__builtin_amdgcn_workgroup_id_x(),
                      __builtin_amdgcn_workgroup_id_y(),
                      __builtin_amdgcn_workgroup_id_z()};
  uint32_t Thread[3] = {__builtin_amdgcn_workitem_id_x(),
                        __builtin_amdgcn_workitem_id_y(),
                        __builtin_amdgcn_workitem_id_z()};
#elif defined(__NVPTX__)
  uint32_t Team[3] = {__nvvm_read_ptx_sreg_ctaid_x(),
                      __nvvm_read_ptx_sreg_ctaid_y(),
                      __nvvm_read_ptx_sreg_ctaid_z()};
  uint32_t Thread[3] = {__nvvm_read_ptx_sreg_tid_x(),
                        __nvvm_read_ptx_sreg_tid_y(),
                        __nvvm_read_ptx_sreg_tid_z()};
#else
  uint32_t Team[3] = {0, 0, 0};
  uint32_t Thread[3] = {0, 0, 0};
#endif
  return inputgenGPUThreadIndex(Factory->NumTeams, Factory->NumThreads, Team,
                                Thread);
}

static InputGenGPUFactorySliceHeader *sliceAt(InputGenGPUFactoryHeader *Factory,
                                              uint64_t ThreadIndex) {
  return (InputGenGPUFactorySliceHeader *)((char *)Factory +
                                           inputgenGPUSliceOffset(
                                               Factory->ObjectsPerThread,
                                               Factory->ObjectBytes,
                                               (uint32_t)ThreadIndex));
}

// A callback only runs after __ig_prepare_thread succeeded for this thread, so
// the factory is set and the hardware IDs match it.
static InputGenGPUFactoryHeader *currentFactory(void) {
  return (InputGenGPUFactoryHeader *)(uintptr_t)__atomic_load_n(
      &FactoryContextBits, __ATOMIC_RELAXED);
}

static InputGenGPUFactorySliceHeader *
currentSlice(InputGenGPUFactoryHeader *Factory) {
  return sliceAt(Factory, threadIndex(Factory));
}

// Record the first error, so the launcher reports the original failure, and
// give back Result for the caller to return. A callback returns its pointer
// unchanged even after an error: the check the pass puts before the access
// stops the function first, so the access never runs.
static void *fail(InputGenGPUFactorySliceHeader *Slice, uint32_t Error,
                  void *Result) {
  if (Slice->Error == INPUTGEN_GPU_FACTORY_ERROR_NONE)
    Slice->Error = Error;
  return Result;
}

// Resolve a logical object index to its fixed object slot.
static char *getObject(const InputGenGPUFactoryHeader *Factory,
                       InputGenGPUFactorySliceHeader *Slice,
                       uint32_t ObjectIndex) {
  return (char *)Slice + inputgenGPUObjectOffset(Factory->ObjectsPerThread,
                                                 Factory->ObjectBytes,
                                                 ObjectIndex);
}

// This GPU thread's slice, or null when the factory is of another version or
// the thread's hardware IDs are outside its geometry.
static InputGenGPUFactorySliceHeader *
findSlice(InputGenGPUFactoryHeader *Factory) {
  if (Factory->Version != INPUTGEN_GPU_FACTORY_VERSION)
    return 0;
  uint64_t ThreadIndex = threadIndex(Factory);
  if (ThreadIndex >= Factory->NumGPUThreads)
    return 0;
  return sliceAt(Factory, ThreadIndex);
}

// Mark the slice as reached by its thread and give its object zero. The
// arguments must fit an object. On replay the host rebuilt the slice from a
// validated record, so what is left to check is that this image is the function
// that was recorded.
static void *prepareSlice(const InputGenGPUFactoryHeader *Factory,
                          InputGenGPUFactorySliceHeader *Slice,
                          uint64_t ArgumentBytes) {
  Slice->Prepared = 1;
  if (ArgumentBytes > Factory->ObjectBytes ||
      Slice->ArgumentBytes != ArgumentBytes)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_LAYOUT, 0);
  return getObject(Factory, Slice, 0);
}

void *__ig_prepare_thread(void *Context, uint64_t ArgumentBytes) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  InputGenGPUFactorySliceHeader *Slice = findSlice(Factory);
  if (!Slice)
    return 0;
  __atomic_store_n(&FactoryContextBits, (uint64_t)(uintptr_t)Factory,
                   __ATOMIC_RELAXED);

  if (Factory->Mode == INPUTGEN_MODE_GENERATE) {
    // Initialize tables and object zero; pointer loads allocate later objects.
    __builtin_memset(
        Slice, 0,
        inputgenGPUSliceBytes(Factory->ObjectsPerThread, Factory->ObjectBytes));
    Slice->ArgumentBytes = ArgumentBytes;
    Slice->ObjectCount = 1;
  }
  return prepareSlice(Factory, Slice, ArgumentBytes);
}

void __ig_store_result(uint64_t Low, uint64_t High, uint32_t Kind) {
  // Keep each user-function return value in its owning GPU thread's slice.
  InputGenGPUFactorySliceHeader *Slice = currentSlice(currentFactory());
  Slice->ResultBits[0] = Low;
  Slice->ResultBits[1] = High;
  Slice->ResultKind = Kind;
}

int32_t __ig_error_pending(void) {
  return currentSlice(currentFactory())->Error !=
         INPUTGEN_GPU_FACTORY_ERROR_NONE;
}

// Only addresses in the factory are checked, from its header to the end of its
// last slice. Any other access is left alone. The pass gives callbacks the
// generic address of a generic or global access, and calls them for no other
// address space, so the address alone decides.
static int inFactory(const InputGenGPUFactoryHeader *Factory, void *Pointer) {
  return (uintptr_t)Pointer - (uintptr_t)Factory <
         inputgenGPUSliceOffset(Factory->ObjectsPerThread, Factory->ObjectBytes,
                                Factory->NumGPUThreads);
}

// Write Target's address into a pointer field, as a pointer of the given value
// kind holds it: a global pointer holds the global form, which only NVPTX
// distinguishes. The field may be anywhere, such as in a packed struct, so its
// bytes are copied rather than stored as a pointer.
static void writePointer(void *Field, void *Target, int32_t ValueKind) {
#if defined(__NVPTX__)
  if (ValueKind == INPUTGEN_GPU_VALUE_GLOBAL_POINTER)
    Target =
        (void *)(uintptr_t)(__attribute__((address_space(1))) char *)Target;
#endif
  (void)ValueKind;
  __builtin_memcpy(Field, &Target, sizeof(Target));
}

// The replay image holds the program's own code, with no callbacks, so its two
// kernels call only the three functions below. None of them uses
// FactoryContextBits.
//
// The first kernel runs in a launch of its own, before the one that runs the
// program: each thread gives every recorded pointer field of its slice its
// first value, in the form the field was first read in. The program may read
// such a field through a load it marked invariant, which may miss a write made
// earlier in the same launch. The host checked the relations.
void __ig_write_pointer_fields(void *Context) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  InputGenGPUFactorySliceHeader *Slice = findSlice(Factory);
  if (!Slice || Factory->Mode != INPUTGEN_MODE_REPLAY)
    return;
  InputGenGPUFactoryPointerRelation *Relations = inputgenGPURelations(Slice);
  for (uint32_t I = 0; I + 1 < Slice->ObjectCount; ++I)
    writePointer(getObject(Factory, Slice, Relations[I].OwnerObject) +
                     Relations[I].FieldOffset,
                 getObject(Factory, Slice, Relations[I].TargetObject) +
                     Relations[I].TargetOffset,
                 (int32_t)Relations[I].ValueKind);
}

void *__ig_prepare_replay(void *Context, uint64_t ArgumentBytes, void **Slice) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  InputGenGPUFactorySliceHeader *Found = findSlice(Factory);
  if (!Found || Factory->Mode != INPUTGEN_MODE_REPLAY)
    return 0;
  *Slice = Found;
  return prepareSlice(Factory, Found, ArgumentBytes);
}

// The program ran unchecked since __ig_prepare_replay and may have overwritten
// the factory header, so use nothing but the slice found before it ran.
void __ig_store_replay_result(void *Slice, uint64_t Low, uint64_t High,
                              uint32_t Kind) {
  InputGenGPUFactorySliceHeader *Header =
      (InputGenGPUFactorySliceHeader *)Slice;
  Header->ResultBits[0] = Low;
  Header->ResultBits[1] = High;
  Header->ResultKind = Kind;
}

// A checked access to a live object's data: the object and offset, and where
// the accessed bytes and their mask and input bytes are.
typedef struct ObjectAccess {
  uint32_t Object;
  uint32_t Offset;
  char *Data;
  unsigned char *Mask;
  char *Input;
} ObjectAccess;

// Check an access and describe it. Object slots are fixed, so the address gives
// the object and the offset within it. Fails for anything else in the factory:
// the slice header, the relation table, an unallocated object slot, an object's
// mask or input region, a misaligned or overlong access, and every address
// outside this thread's slice, where the computed index is past ObjectCount.
static int findObject(const InputGenGPUFactoryHeader *Factory,
                      InputGenGPUFactorySliceHeader *Slice, void *Pointer,
                      int64_t Size, int64_t Alignment, ObjectAccess *Access) {
  uint64_t Address = (uintptr_t)Pointer - (uintptr_t)Slice;
  uint64_t Storage = inputgenGPUObjectOffset(Factory->ObjectsPerThread,
                                             Factory->ObjectBytes, 0);
  if (Address < Storage)
    return 0;
  uint64_t SlotBytes = 3 * Factory->ObjectBytes;
  uint64_t Index = (Address - Storage) / SlotBytes;
  if (Index >= Slice->ObjectCount)
    return 0;
  uint64_t Offset = (Address - Storage) % SlotBytes;
  uint64_t Capacity =
      inputgenGPUObjectCapacity(Slice, Factory->ObjectBytes, (uint32_t)Index);
  if (Offset > Capacity || (uint64_t)Size > Capacity - Offset ||
      ((uintptr_t)Pointer & ((uintptr_t)Alignment - 1)) != 0)
    return 0;
  Access->Object = (uint32_t)Index;
  Access->Offset = (uint32_t)Offset;
  Access->Data = (char *)Pointer;
  Access->Mask = (unsigned char *)Pointer + Factory->ObjectBytes;
  Access->Input = (char *)Pointer + 2 * Factory->ObjectBytes;
  return 1;
}

// The relation of the pointer field being accessed. Generation creates it on
// the field's first touch, a load of a pointer of kind ValueKind, reserving the
// next object; replay requires it. Returns null after recording an error.
static InputGenGPUFactoryPointerRelation *
relationFor(const InputGenGPUFactoryHeader *Factory,
            InputGenGPUFactorySliceHeader *Slice, const ObjectAccess *Access,
            int32_t ValueKind) {
  InputGenGPUFactoryPointerRelation *Relations = inputgenGPURelations(Slice);
  for (uint32_t I = 0; I + 1 < Slice->ObjectCount; ++I)
    if (Relations[I].OwnerObject == Access->Object &&
        Relations[I].FieldOffset == Access->Offset)
      return &Relations[I];
  if (Factory->Mode != INPUTGEN_MODE_GENERATE)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY, 0);
  if (Slice->ObjectCount >= Factory->ObjectsPerThread)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_CAPACITY, 0);
  InputGenGPUFactoryPointerRelation *Relation =
      &Relations[Slice->ObjectCount - 1];
  Relation->OwnerObject = Access->Object;
  Relation->FieldOffset = Access->Offset;
  Relation->TargetObject = Slice->ObjectCount++;
  Relation->TargetOffset = 0;
  Relation->ValueKind = (uint32_t)ValueKind;
  Relation->Reserved = 0;
  return Relation;
}

// A store or a pointer load supplies the bytes itself, so any byte no read got
// to first is not input.
static void markNotInput(const ObjectAccess *Access, int64_t Size) {
  for (uint32_t I = 0; I < (uint32_t)Size; ++I)
    if (Access->Mask[I] == INPUTGEN_GPU_BYTE_UNSEEN)
      Access->Mask[I] = INPUTGEN_GPU_BYTE_NOT_INPUT;
}

// Scramble the bits of X, as the finalizer of splitmix64 does.
static uint64_t mix(uint64_t X) {
  X ^= X >> 30;
  X *= 0xbf58476d1ce4e5b9ULL;
  X ^= X >> 27;
  X *= 0x94d049bb133111ebULL;
  return X ^ (X >> 31);
}

// The sixteenths from the first at or above Min to the last at or below Max,
// in units of 1/16; First is above Last when there is none. Min and Max are
// within the host-checked floating-point range, so these fit.
static void sixteenths(double Min, double Max, int64_t *First, int64_t *Last) {
  double Lowest = Min * 16, Highest = Max * 16;
  *First = (int64_t)Lowest;
  *Last = (int64_t)Highest;
  *First += *First < Lowest;
  *Last -= *Last > Highest;
}

// The bands of the non-negative halves that are multiples of 1/16, in
// sixteenths: band 0 is every sixteenth below 128; band B from 1 to 9 holds the
// values from 2^(B+6) below 2^(B+7), which have ten bits of mantissa, so a step
// of 2^B sixteenths. Band 9 ends at 65504, the largest finite half. Each band
// starts and ends on a multiple of its step. Computed rather than tabled, so
// that the runtime reads no constant memory.
#define HALF_BANDS 10

// The multiples of Step from Lo to Hi that lie from Min to Max. Lo, Hi, Min
// and Max are not negative, and Lo and Hi are multiples of Step.
static int64_t countMultiples(int64_t Lo, int64_t Hi, int64_t Step, int64_t Min,
                              int64_t Max, int64_t *First) {
  Lo = Lo > Min ? Lo : (Min + Step - 1) / Step * Step;
  Hi = Hi < Max ? Hi : Max / Step * Step;
  *First = Lo;
  return Lo <= Hi ? (Hi - Lo) / Step + 1 : 0;
}

// The magnitudes, in sixteenths, of the halves that are multiples of 1/16 from
// Min to Max sixteenths, all at least zero; with Index below their count,
// stores the Index-th in *Value and returns the count.
static int64_t halfMagnitudes(int64_t Min, int64_t Max, uint64_t Index,
                              int64_t *Value) {
  int64_t Count = 0;
  for (int Band = 0; Band < HALF_BANDS; ++Band) {
    int64_t Step = (int64_t)1 << Band;
    int64_t Lo = Band ? (int64_t)2048 << (Band - 1) : 0;
    int64_t Hi = Band ? ((int64_t)4096 << (Band - 1)) - Step : 2047;
    int64_t First;
    int64_t InBand = countMultiples(Lo, Hi, Step, Min, Max, &First);
    if (Index >= (uint64_t)Count && Index < (uint64_t)(Count + InBand))
      *Value = First + (int64_t)(Index - (uint64_t)Count) * Step;
    Count += InBand;
  }
  return Count;
}

// The bits of the half K/16, which is exact.
static uint16_t halfBits(int64_t K) {
  uint16_t Sign = K < 0 ? 0x8000 : 0;
  uint64_t A = (uint64_t)(K < 0 ? -K : K);
  if (!A)
    return Sign;
  int E = 63 - __builtin_clzll(A);
  // A = 1.M * 2^E, so the value is 1.M * 2^(E - 4), with exponent field E + 11.
  uint64_t Mantissa = E <= 10 ? A << (10 - E) : A >> (E - 10);
  return (uint16_t)(Sign | (uint16_t)(E + 11) << 10 | (Mantissa & 0x3ff));
}

// Fabricate the value of an unseen input in Bits, low word first, and return
// whether there is one. It depends only on the thread's seed and the accessed
// field, not on the order of loads. Integers are from IntMin to IntMax, so the user can keep
// sizes and indices small and positive, and keep to what the access holds as a
// signed integer, so they read back unchanged; there is none when no value of
// the range fits the access. Floating-point values are multiples of 1/16 from
// FloatMin to FloatMax, exact in both formats; the host checked that the range
// has one. Either is drawn from the part of its range from HintMin to HintMax
// instead, if that part has a value; so a hint never leaves the range, and
// INT64_MIN to INT64_MAX, or any HintMin above HintMax, changes nothing.
//
// An exact hint (INPUTGEN_GPU_VALUE_EXACT_HINT), taken from the constants the
// program compares the integer against, is the exception when it lies wholly
// outside the range: its values are then drawn from HintMin to HintMax within
// what the access holds, and the range applies only when no such value exists.
// An exact hint with a value in the range keeps to the range like any other, so
// a guard such as n > 0 still gives 0 or 1, not -1.
//
// Candidates, constants too far apart for one interval, come first: with N of
// them that the access holds, the value is one of those N, or, as often as each,
// a value equal to none of them, so that every branch they decide is taken.
// That value is the range's, unless it is a candidate: then the nearest value
// above it through the run of consecutive candidates that the access holds, or
// failing that, below. With no candidate the access holds, the hint is ignored.
//
// An ascending integer, one of a pair of consecutive loop bounds, is element k
// (its offset in the object over its size) of an ascending array: Lo + k * D
// plus a seeded step from 0 to D, at most Hi, where Lo is the range's minimum
// raised to HintMin, Hi the range's maximum and D its span over twice HintMax,
// the number of elements the pass expects, and at least 1. Consecutive
// elements then differ by D minus one step plus the next, never less than 0,
// whatever the order of the loads, and every value stays in the range.
//
// A 128-bit integer is an integer of the range, as it would be at 64 bits,
// sign-extended. A half is drawn evenly from the multiples of 1/16 in the
// floating-point range that half holds exactly, which are all of them below
// 128 and fewer above, up to 65504; there is none when the range holds no
// such value. Neither takes a hint.
// Whether Value is one of the Count candidates.
static int isCandidate(const int64_t *Candidates, int32_t Count,
                       int64_t Value) {
  for (int32_t I = 0; I < Count; ++I)
    if (Candidates[I] == Value)
      return 1;
  return 0;
}

// A value from Lowest to Highest that is none of the candidates, starting from
// Start: the first non-candidate above it, else below it. The candidates are
// at most a few, far fewer than the values of any access, so one exists.
static int64_t nonCandidate(const int64_t *Candidates, int32_t Count,
                            int64_t Start, int64_t Lowest, int64_t Highest) {
  int64_t Value = Start;
  while (isCandidate(Candidates, Count, Value) && Value < Highest)
    ++Value;
  if (!isCandidate(Candidates, Count, Value))
    return Value;
  Value = Start;
  while (isCandidate(Candidates, Count, Value) && Value > Lowest)
    --Value;
  return Value;
}

static int generatedBits(const InputGenGPUFactoryHeader *Factory,
                         const ObjectAccess *Access, int64_t Size,
                         int32_t ValueKind, int64_t HintMin, int64_t HintMax,
                         const int64_t *Candidates, int32_t CandidateCount,
                         uint64_t Bits[2]) {
  uint64_t Seed = Factory->Seed + threadIndex(Factory);
  uint64_t Field = (uint64_t)Access->Object << 32 | Access->Offset;
  uint64_t Random = mix(mix(Seed + 0x9e3779b97f4a7c15ULL) ^ Field);
  int Ascending = (ValueKind & INPUTGEN_GPU_VALUE_ASCENDING) != 0;
  int Exact = (ValueKind & INPUTGEN_GPU_VALUE_EXACT_HINT) != 0;
  ValueKind &= ~(INPUTGEN_GPU_VALUE_ASCENDING | INPUTGEN_GPU_VALUE_EXACT_HINT);
  Bits[1] = 0;
  if (ValueKind == INPUTGEN_GPU_VALUE_INTEGER128) {
    int64_t Min = Factory->IntMin, Max = Factory->IntMax;
    uint64_t Span = (uint64_t)Max - (uint64_t)Min;
    Bits[0] =
        (uint64_t)Min + (Span == UINT64_MAX ? Random : Random % (Span + 1));
    Bits[1] = (int64_t)Bits[0] < 0 ? UINT64_MAX : 0;
    return 1;
  }
  if (ValueKind == INPUTGEN_GPU_VALUE_HALF) {
    int64_t First, Last, Unused = 0;
    sixteenths(Factory->FloatMin, Factory->FloatMax, &First, &Last);
    // The non-negative values, then the negative ones by their magnitudes.
    int64_t Positive = Last < 0 ? 0
                                : halfMagnitudes(First > 0 ? First : 0, Last,
                                                 UINT64_MAX, &Unused);
    int64_t Negative =
        First >= 0 ? 0
                   : halfMagnitudes(Last < -1 ? -Last : 1, -First, UINT64_MAX,
                                    &Unused);
    if (!Positive && !Negative)
      return 0;
    uint64_t Index = Random % (uint64_t)(Positive + Negative);
    int64_t K = 0;
    if (Index < (uint64_t)Positive) {
      halfMagnitudes(First > 0 ? First : 0, Last, Index, &K);
    } else {
      halfMagnitudes(Last < -1 ? -Last : 1, -First, Index - (uint64_t)Positive,
                     &K);
      K = -K;
    }
    Bits[0] = halfBits(K);
    return 1;
  }
  if (ValueKind == INPUTGEN_GPU_VALUE_INTEGER) {
    // What the access holds as a signed integer.
    int64_t Lowest = INT64_MIN, Highest = INT64_MAX;
    if (Size < 8) {
      int64_t Limit = (int64_t)1 << (8 * Size - 1);
      Lowest = -Limit;
      Highest = Limit - 1;
    }
    int64_t Min = Factory->IntMin > Lowest ? Factory->IntMin : Lowest;
    int64_t Max = Factory->IntMax < Highest ? Factory->IntMax : Highest;
    if (CandidateCount > 0) {
      // The candidates the access holds.
      int32_t Usable = 0;
      for (int32_t I = 0; I < CandidateCount; ++I)
        Usable += Candidates[I] >= Lowest && Candidates[I] <= Highest;
      if (Usable) {
        uint64_t Choice = Random % (uint64_t)(Usable + 1);
        for (int32_t I = 0; I < CandidateCount; ++I) {
          if (Candidates[I] < Lowest || Candidates[I] > Highest)
            continue;
          if (Choice-- == 0) {
            Bits[0] = (uint64_t)Candidates[I];
            return 1;
          }
        }
        // A value of the range, from another part of Random, or with an
        // empty range the least usable candidate, moved off the candidates.
        int64_t Start = Lowest;
        if (Min <= Max) {
          uint64_t Span = (uint64_t)Max - (uint64_t)Min;
          uint64_t Other = mix(Random);
          Start = (int64_t)((uint64_t)Min +
                            (Span == UINT64_MAX ? Other : Other % (Span + 1)));
        } else {
          for (int32_t I = CandidateCount - 1; I >= 0; --I)
            if (Candidates[I] >= Lowest && Candidates[I] <= Highest)
              Start = Candidates[I];
        }
        Bits[0] = (uint64_t)nonCandidate(Candidates, CandidateCount, Start,
                                         Lowest, Highest);
        return 1;
      }
      // No candidate fits, so the hint means nothing.
      Exact = 0;
      HintMin = INT64_MIN;
      HintMax = INT64_MAX;
    }
    if (Exact && HintMin <= HintMax && (HintMax < Min || HintMin > Max)) {
      int64_t Lo = HintMin > Lowest ? HintMin : Lowest;
      int64_t Hi = HintMax < Highest ? HintMax : Highest;
      if (Lo <= Hi) {
        uint64_t Span = (uint64_t)Hi - (uint64_t)Lo;
        Bits[0] = (uint64_t)Lo +
                  (Span == UINT64_MAX ? Random : Random % (Span + 1));
        return 1;
      }
    }
    if (Min > Max)
      return 0;
    if (Ascending) {
      int Hinted = HintMin <= HintMax;
      int64_t Lo = Hinted && HintMin > Min && HintMin <= Max ? HintMin : Min;
      uint64_t Elements = Hinted && HintMax > 0 ? (uint64_t)HintMax : 1;
      uint64_t Span = (uint64_t)Max - (uint64_t)Lo;
      uint64_t Step = Span / Elements / 2;
      Step = Step ? Step : 1;
      uint64_t Element = Access->Offset / (uint64_t)Size;
      uint64_t Extra = Random % (Step + 1);
      uint64_t Above = Element > Span / Step ? Span : Element * Step;
      Above = Span - Above < Extra ? Span : Above + Extra;
      Bits[0] = (uint64_t)Lo + Above;
      return 1;
    }
    if (HintMin <= HintMax && HintMin <= Max && HintMax >= Min) {
      Min = HintMin > Min ? HintMin : Min;
      Max = HintMax < Max ? HintMax : Max;
    }
    // The span of a full int64_t range does not fit, so use the bits as they
    // are.
    uint64_t Span = (uint64_t)Max - (uint64_t)Min;
    Bits[0] =
        (uint64_t)Min + (Span == UINT64_MAX ? Random : Random % (Span + 1));
    return 1;
  }
  // The sixteenths of the range, or of its hinted part if it has one. They are
  // within 2^24 of zero, so exact in a float.
  int64_t First, Last;
  sixteenths(Factory->FloatMin, Factory->FloatMax, &First, &Last);
  double Min =
      (double)HintMin > Factory->FloatMin ? (double)HintMin : Factory->FloatMin;
  double Max =
      (double)HintMax < Factory->FloatMax ? (double)HintMax : Factory->FloatMax;
  // Only an overlap lies within the range, so only it converts safely.
  if (HintMin <= HintMax && Min <= Max) {
    int64_t HintFirst, HintLast;
    sixteenths(Min, Max, &HintFirst, &HintLast);
    if (HintFirst <= HintLast) {
      First = HintFirst;
      Last = HintLast;
    }
  }
  double Point =
      (double)(First + (int64_t)(Random % (uint64_t)(Last - First + 1))) / 16;
  union {
    float Float;
    double Double;
    uint32_t FloatBits;
    uint64_t DoubleBits;
  } Value;
  if (ValueKind == INPUTGEN_GPU_VALUE_FLOAT) {
    Value.Float = (float)Point;
    Bits[0] = Value.FloatBits;
  } else {
    Value.Double = Point;
    Bits[0] = Value.DoubleBits;
  }
  return 1;
}

void *__ig_pre_load(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                    int64_t Alignment, int32_t ValueKind, int64_t HintMin,
                    int64_t HintMax, const int64_t *Candidates,
                    int32_t CandidateCount) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = currentSlice(Factory);
  (void)PointerAS;
  if (!inFactory(Factory, Pointer))
    return Pointer;
  ObjectAccess Access;
  if (!findObject(Factory, Slice, Pointer, ValueSize, Alignment, &Access))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, Pointer);

  if (ValueKind == INPUTGEN_GPU_VALUE_POINTER ||
      ValueKind == INPUTGEN_GPU_VALUE_GLOBAL_POINTER) {
    // Pointer fields record object relationships, never a serialized address.
    if (ValueSize != (int64_t)sizeof(void *))
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
    // As for scalars, the first touch decides. A field the program or an
    // earlier load already wrote holds its pointer, so the load reads it. Only
    // an unseen field takes its initial value from a relation. Any byte read as
    // a scalar input, or a field only partly written, has no pointer value.
    uint32_t Unseen = 0, NotInput = 0;
    for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I) {
      Unseen += Access.Mask[I] == INPUTGEN_GPU_BYTE_UNSEEN;
      NotInput += Access.Mask[I] == INPUTGEN_GPU_BYTE_NOT_INPUT;
    }
    if (NotInput == (uint32_t)ValueSize)
      return Pointer;
    if (Unseen != (uint32_t)ValueSize)
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
    InputGenGPUFactoryPointerRelation *Relation =
        relationFor(Factory, Slice, &Access, ValueKind);
    if (!Relation)
      return Pointer;
    writePointer(Pointer,
                 getObject(Factory, Slice, Relation->TargetObject) +
                     Relation->TargetOffset,
                 ValueKind);
    markNotInput(&Access, ValueSize);
    return Pointer;
  }

  if (ValueKind != INPUTGEN_GPU_VALUE_INTEGER &&
      ValueKind !=
          (INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_ASCENDING) &&
      ValueKind !=
          (INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_EXACT_HINT) &&
      ValueKind != INPUTGEN_GPU_VALUE_FLOAT &&
      ValueKind != INPUTGEN_GPU_VALUE_DOUBLE &&
      !(ValueKind == INPUTGEN_GPU_VALUE_HALF && ValueSize == 2) &&
      !(ValueKind == INPUTGEN_GPU_VALUE_INTEGER128 && ValueSize == 16))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
  // Only unseen bytes take a generated value, so generate only when there is
  // one, and never on replay, whose input is all in the record.
  uint32_t First = 0;
  while (First < (uint32_t)ValueSize &&
         Access.Mask[First] != INPUTGEN_GPU_BYTE_UNSEEN)
    ++First;
  if (First == (uint32_t)ValueSize)
    return Pointer;
  if (Factory->Mode == INPUTGEN_MODE_REPLAY)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY, Pointer);
  uint64_t Bits[2] = {0, 0};
  // No value of the range fits this access.
  if (!generatedBits(Factory, &Access, ValueSize, ValueKind, HintMin, HintMax,
                     Candidates, CandidateCount, Bits))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
  for (uint32_t I = First; I < (uint32_t)ValueSize; ++I) {
    if (Access.Mask[I] != INPUTGEN_GPU_BYTE_UNSEEN)
      continue;
    Access.Data[I] = Access.Input[I] = (char)(Bits[I / 8] >> (I % 8 * 8));
    Access.Mask[I] = INPUTGEN_GPU_BYTE_INPUT;
  }
  return Pointer;
}

void *__ig_pre_store(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                     int64_t Alignment, int32_t ValueKind) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = currentSlice(Factory);
  (void)PointerAS;
  (void)ValueKind;
  if (!inFactory(Factory, Pointer))
    return Pointer;
  ObjectAccess Access;
  if (!findObject(Factory, Slice, Pointer, ValueSize, Alignment, &Access))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, Pointer);
  markNotInput(&Access, ValueSize);
  return Pointer;
}

void __ig_pre_memset(void *Pointer, int32_t PointerAS, uint64_t Size) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = currentSlice(Factory);
  (void)PointerAS;
  if (Size == 0)
    return;
  // A range starting outside the factory is left alone unless it wraps around
  // the address space or reaches the factory: its distance to the factory is
  // the most it may write.
  if (!inFactory(Factory, Pointer)) {
    if (Size - 1 > UINTPTR_MAX - (uintptr_t)Pointer ||
        Size > (uintptr_t)Factory - (uintptr_t)Pointer)
      fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
    return;
  }
  ObjectAccess Access;
  if (Size > Factory->ObjectBytes ||
      !findObject(Factory, Slice, Pointer, (int64_t)Size, 1, &Access)) {
    fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
    return;
  }
  markNotInput(&Access, (int64_t)Size);
}
