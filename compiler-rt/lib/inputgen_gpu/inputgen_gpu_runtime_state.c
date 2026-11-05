//===-- InputGen GPU Runtime State ---------------------------------------===//

#include "inputgen_gpu_runtime_internal.h"

// Keep the launch-wide context word in AS1, a device-global address space on
// the supported targets, and derive each GPU thread's slice from its hardware
// IDs. User-visible pointers are generic AS0 addresses into the fixed slice.
static __attribute__((address_space(1))) uint64_t FactoryContextBits;

// Map this GPU thread's hardware IDs to its slice, giving NumGPUThreads or more
// when they do not match the factory.
static uint64_t threadIndex(const InputGenGPUFactoryHeader *Factory) {
#if defined(__AMDGCN__)
  uint64_t WorkgroupIndex = __builtin_amdgcn_workgroup_id_x();
  uint64_t WorkitemIndex = __builtin_amdgcn_workitem_id_x();
#elif defined(__NVPTX__)
  uint64_t WorkgroupIndex = __nvvm_read_ptx_sreg_ctaid_x();
  uint64_t WorkitemIndex = __nvvm_read_ptx_sreg_tid_x();
#else
  uint64_t WorkgroupIndex = 0;
  uint64_t WorkitemIndex = 0;
#endif
  if (WorkitemIndex >= Factory->ThreadsPerTeam)
    return Factory->NumGPUThreads;
  return WorkgroupIndex * Factory->ThreadsPerTeam + WorkitemIndex;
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
  return (InputGenGPUFactoryHeader *)(uintptr_t)FactoryContextBits;
}

static InputGenGPUFactorySliceHeader *
currentSlice(InputGenGPUFactoryHeader *Factory) {
  return sliceAt(Factory, threadIndex(Factory));
}

// Record the first error, so the launcher reports the original failure. The
// result is what a callback returns: a replaced access must still get a
// dereferenceable address, and the header's scratch is 8-byte aligned and all
// supported access sizes are at most eight bytes.
static void *fail(InputGenGPUFactorySliceHeader *Slice, uint32_t Error) {
  if (Slice->Error == INPUTGEN_GPU_FACTORY_ERROR_NONE)
    Slice->Error = Error;
  return &Slice->ErrorScratch;
}

// Resolve a logical object index to its deterministic fixed slot.
static char *getObject(const InputGenGPUFactoryHeader *Factory,
                       InputGenGPUFactorySliceHeader *Slice,
                       uint32_t ObjectIndex) {
  return (char *)Slice + inputgenGPUObjectOffset(Factory->ObjectsPerThread,
                                                 Factory->ObjectBytes,
                                                 ObjectIndex);
}

void *__ig_prepare_thread(void *Context, uint64_t ArgumentBytes) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  if (!Factory || Factory->Magic != INPUTGEN_GPU_FACTORY_SLICE_MAGIC ||
      Factory->Version != INPUTGEN_GPU_FACTORY_VERSION)
    return 0;
  uint64_t ThreadIndex = threadIndex(Factory);
  if (ThreadIndex >= Factory->NumGPUThreads)
    return 0;
  FactoryContextBits = (uint64_t)(uintptr_t)Factory;
  InputGenGPUFactorySliceHeader *Slice = sliceAt(Factory, ThreadIndex);

  if (Factory->Mode == INPUTGEN_MODE_GENERATE) {
    // Initialize tables and object zero; pointer loads allocate later objects.
    __builtin_memset(Slice, 0,
                     inputgenGPUSliceBytes(Factory->ObjectsPerThread,
                                           Factory->ObjectBytes));
    Slice->ArgumentBytes = ArgumentBytes;
    Slice->ObjectCount = 1;
  }
  // Mark the slice as reached in both modes, so that the host rejects a slice
  // no thread prepared instead of reading its empty result as success.
  Slice->Magic = INPUTGEN_GPU_FACTORY_SLICE_MAGIC;
  // The arguments must fit an object. On replay the host rebuilt the slice from
  // a validated record, so what is left to check is that this image is the
  // function that was recorded.
  if (ArgumentBytes > Factory->ObjectBytes ||
      Slice->ArgumentBytes != ArgumentBytes) {
    fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_LAYOUT);
    return 0;
  }
  return getObject(Factory, Slice, 0);
}

void __ig_store_result(uint64_t Bits, uint32_t Size) {
  // Keep each user-function return value in its owning GPU thread's slice.
  InputGenGPUFactorySliceHeader *Slice = currentSlice(currentFactory());
  Slice->ResultBits = Bits;
  Slice->ResultSize = Size;
}

int32_t __ig_error_pending(void) {
  return currentSlice(currentFactory())->Error !=
         INPUTGEN_GPU_FACTORY_ERROR_NONE;
}

static uint64_t generatedBits(int32_t ValueKind) {
  // Fabricate the deterministic scalar value used for unseen generated input.
  if (ValueKind == INPUTGEN_GPU_VALUE_INTEGER)
    return 9;
  return ValueKind == INPUTGEN_GPU_VALUE_FLOAT ? 0x41100000ULL
                                               : 0x4022000000000000ULL;
}

// Only generic addresses in this thread's slice belong to the factory. Any
// other access is left alone.
static int inSlice(const InputGenGPUFactoryHeader *Factory,
                   const InputGenGPUFactorySliceHeader *Slice, void *Pointer,
                   int32_t PointerAS) {
  return PointerAS == 0 &&
         (uintptr_t)Pointer - (uintptr_t)Slice <
             inputgenGPUSliceBytes(Factory->ObjectsPerThread,
                                   Factory->ObjectBytes);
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

// Check an access and describe it. Slots are fixed, so the address gives the
// object and the offset within it. Fails for anything else in the slice: the
// header, the relation table, an unallocated slot, an object's mask or input
// region, or a misaligned or overlong access.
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

// The relation of the pointer slot being accessed. Generation creates it on the
// first load, reserving the next object; replay requires it. Returns null after
// recording an error.
static InputGenGPUFactoryPointerRelation *
relationFor(const InputGenGPUFactoryHeader *Factory,
            InputGenGPUFactorySliceHeader *Slice, const ObjectAccess *Access) {
  InputGenGPUFactoryPointerRelation *Relations = inputgenGPURelations(Slice);
  for (uint32_t I = 0; I + 1 < Slice->ObjectCount; ++I)
    if (Relations[I].OwnerObject == Access->Object &&
        Relations[I].SlotOffset == Access->Offset)
      return &Relations[I];
  if (Factory->Mode != INPUTGEN_MODE_GENERATE) {
    fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
    return 0;
  }
  if (Slice->ObjectCount >= Factory->ObjectsPerThread) {
    fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_CAPACITY);
    return 0;
  }
  InputGenGPUFactoryPointerRelation *Relation =
      &Relations[Slice->ObjectCount - 1];
  Relation->OwnerObject = Access->Object;
  Relation->SlotOffset = Access->Offset;
  Relation->TargetObject = Slice->ObjectCount++;
  Relation->TargetOffset = 0;
  return Relation;
}

// A store or a pointer load supplies the bytes itself, so any byte no read got
// to first is not input.
static void markNotInput(const ObjectAccess *Access, int64_t Size) {
  for (uint32_t I = 0; I < (uint32_t)Size; ++I)
    if (Access->Mask[I] == INPUTGEN_GPU_BYTE_UNSEEN)
      Access->Mask[I] = INPUTGEN_GPU_BYTE_NOT_INPUT;
}

void *__ig_pre_load(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                    int64_t Alignment, int32_t ValueKind) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = currentSlice(Factory);
  if (!inSlice(Factory, Slice, Pointer, PointerAS))
    return Pointer;
  ObjectAccess Access;
  if (!findObject(Factory, Slice, Pointer, ValueSize, Alignment, &Access))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  if (ValueKind == INPUTGEN_GPU_VALUE_POINTER) {
    // Pointer slots record object relationships, never a serialized address.
    if (ValueSize != (int64_t)sizeof(void *))
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
    InputGenGPUFactoryPointerRelation *Relation =
        relationFor(Factory, Slice, &Access);
    if (!Relation)
      return &Slice->ErrorScratch;
    *(void **)Pointer = getObject(Factory, Slice, Relation->TargetObject) +
                        Relation->TargetOffset;
    markNotInput(&Access, ValueSize);
    return Pointer;
  }

  if (ValueKind != INPUTGEN_GPU_VALUE_INTEGER &&
      ValueKind != INPUTGEN_GPU_VALUE_FLOAT &&
      ValueKind != INPUTGEN_GPU_VALUE_DOUBLE)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  uint64_t Bits = generatedBits(ValueKind);
  for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I) {
    if (Access.Mask[I] != INPUTGEN_GPU_BYTE_UNSEEN)
      continue;
    if (Factory->Mode == INPUTGEN_MODE_REPLAY)
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
    Access.Data[I] = Access.Input[I] = (char)(Bits >> (I * 8));
    Access.Mask[I] = INPUTGEN_GPU_BYTE_INPUT;
  }
  return Pointer;
}

void *__ig_pre_store(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                     int64_t Alignment, int32_t ValueKind) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = currentSlice(Factory);
  if (!inSlice(Factory, Slice, Pointer, PointerAS))
    return Pointer;
  ObjectAccess Access;
  if (!findObject(Factory, Slice, Pointer, ValueSize, Alignment, &Access))
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  markNotInput(&Access, ValueSize);
  return Pointer;
}
