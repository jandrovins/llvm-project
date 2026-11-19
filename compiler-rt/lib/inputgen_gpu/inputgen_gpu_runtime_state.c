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
#include "inputgen_gpu_value_draw.h"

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
// The generate image's input globals, the same for every thread of a launch.
static __attribute__((address_space(1))) uint64_t InputGlobalsBits;
static __attribute__((address_space(1))) uint32_t InputGlobalCount;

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
  Relation->Live = 0;
  return Relation;
}

// A store or a pointer load supplies the bytes itself, so any byte no read got
// to first is not input.
static void markNotInput(const ObjectAccess *Access, int64_t Size) {
  for (uint32_t I = 0; I < (uint32_t)Size; ++I)
    if (Access->Mask[I] == INPUTGEN_GPU_BYTE_UNSEEN)
      Access->Mask[I] = INPUTGEN_GPU_BYTE_NOT_INPUT;
}

// The value of an unseen input, drawn from the thread's seed and the accessed
// field, so it does not depend on the order of loads.
static int generatedBits(const InputGenGPUFactoryHeader *Factory,
                         const ObjectAccess *Access, int64_t Size,
                         int32_t ValueKind, int64_t HintMin, int64_t HintMax,
                         const int64_t *Candidates, int32_t CandidateCount,
                         uint64_t Bits[2]) {
  uint64_t Seed = Factory->Seed + threadIndex(Factory);
  uint64_t Field = (uint64_t)Access->Object << 32 | Access->Offset;
  uint64_t Random =
      inputgenGPUMix(inputgenGPUMix(Seed + 0x9e3779b97f4a7c15ULL) ^ Field);
  InputGenGPUValueRanges Ranges = {Factory->IntMin, Factory->IntMax,
                                   Factory->FloatMin, Factory->FloatMax};
  return inputgenGPUDrawValue(&Ranges, Random, Access->Offset, Size, ValueKind,
                              HintMin, HintMax, Candidates, CandidateCount,
                              Bits);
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

void *__ig_pre_memset(void *Pointer, int32_t PointerAS, uint64_t Size,
                      uint64_t Alignment) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = currentSlice(Factory);
  (void)PointerAS;
  if (Size == 0)
    return Pointer;
  // A range starting outside the factory is left alone unless it wraps around
  // the address space or reaches the factory: its distance to the factory is
  // the most it may write.
  if (!inFactory(Factory, Pointer)) {
    if (Size - 1 > UINTPTR_MAX - (uintptr_t)Pointer ||
        Size > (uintptr_t)Factory - (uintptr_t)Pointer)
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
    return Pointer;
  }
  ObjectAccess Access;
  if (Size > Factory->ObjectBytes ||
      !findObject(Factory, Slice, Pointer, (int64_t)Size, (int64_t)Alignment,
                  &Access))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
  markNotInput(&Access, (int64_t)Size);
  return Access.Data;
}

void __ig_check_segment_cast(void *Pointer) {
  // No real address carries the tag, so any value that does came from a token.
  if (inputgenGPUHasPointerTag((uint64_t)(uintptr_t)Pointer))
    fail(currentSlice(currentFactory()), INPUTGEN_GPU_FACTORY_ERROR_SEGMENT_CAST,
         0);
}

void __ig_set_input_globals(const void *Table, uint32_t Count) {
  __atomic_store_n(&InputGlobalsBits, (uint64_t)(uintptr_t)Table,
                   __ATOMIC_RELAXED);
  __atomic_store_n(&InputGlobalCount, Count, __ATOMIC_RELAXED);
}

// Whether [Begin, Begin + Size) overlaps [Address, Address + Bytes).
static int overlaps(uint64_t Begin, uint64_t Size, uint64_t Address,
                    uint64_t Bytes) {
  return Size && Bytes && Begin < Address + Bytes && Address < Begin + Size;
}

// Whether Size bytes at Begin overlap an input global, or with Fields only
// one of its pointer fields.
static int readsInputGlobal(uint64_t Begin, uint64_t Size, int Fields) {
  const InputGenGPUInputGlobal *Globals =
      (const InputGenGPUInputGlobal *)(uintptr_t)__atomic_load_n(
          &InputGlobalsBits, __ATOMIC_RELAXED);
  uint32_t Count = __atomic_load_n(&InputGlobalCount, __ATOMIC_RELAXED);
  for (uint32_t G = 0; G < Count; ++G) {
    const InputGenGPUInputGlobal *Global = &Globals[G];
    if (!overlaps(Begin, Size, Global->Address, Global->Size))
      continue;
    if (!Fields)
      return 1;
    const InputGenGPUPointerRun *Runs =
        (const InputGenGPUPointerRun *)(uintptr_t)Global->PointerRuns;
    for (uint32_t R = 0; R < Global->PointerRunCount; ++R)
      for (uint32_t E = 0; E < Runs[R].Count; ++E)
        if (overlaps(Begin, Size,
                     Global->Address + Runs[R].Offset + E * Runs[R].Stride,
                     Runs[R].Size))
          return 1;
  }
  return 0;
}

void __ig_check_global_pointer_load(void *Pointer, int64_t Size) {
  if (readsInputGlobal((uint64_t)(uintptr_t)Pointer, (uint64_t)Size, 0))
    fail(currentSlice(currentFactory()), INPUTGEN_GPU_FACTORY_ERROR_TYPE,
         Pointer);
}

void __ig_check_global_copy(void *Source, int64_t Size, int32_t Strict) {
  if (readsInputGlobal((uint64_t)(uintptr_t)Source, (uint64_t)Size, !Strict))
    fail(currentSlice(currentFactory()), INPUTGEN_GPU_FACTORY_ERROR_TYPE,
         Source);
}

void __ig_setup_globals(void *Context, const void *Globals, uint32_t Count) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  if (threadIndex(Factory) != 0)
    return;
  const InputGenGPUImageGlobal *Image = (const InputGenGPUImageGlobal *)Globals;
  InputGenGPUFactoryGlobal *Table =
      (InputGenGPUFactoryGlobal *)((char *)Factory +
                                   inputgenGPUGlobalSectionOffset(
                                       Factory->ObjectsPerThread,
                                       Factory->ObjectBytes,
                                       Factory->NumGPUThreads));
  // Each of the factory's globals is in the image, with its size. Hashes are
  // distinct on both sides, so equal counts then mean the same set.
  for (uint32_t I = 0; I < Factory->GlobalCount; ++I) {
    uint32_t Found = Count;
    for (uint32_t J = 0; J < Count; ++J)
      if (Image[J].NameHash == Table[I].NameHash)
        Found = J;
    if (Found == Count || Image[Found].Size != Table[I].Size) {
      Factory->GlobalMismatch = I + 1;
      return;
    }
  }
  if (Count != Factory->GlobalCount) {
    Factory->GlobalMismatch = Factory->GlobalCount + 1;
    return;
  }
  Factory->GlobalMismatch = 0;
  for (uint32_t I = 0; I < Factory->GlobalCount; ++I)
    for (uint32_t J = 0; J < Count; ++J) {
      if (Image[J].NameHash != Table[I].NameHash)
        continue;
      uint64_t Address = Image[J].Address;
#if defined(__NVPTX__)
      // The host writes through the global form.
      if (Address)
        Address = (uint64_t)(uintptr_t)(__attribute__((
            address_space(1))) char *)(uintptr_t)Address;
#endif
      Table[I].Address = Address;
    }
}
