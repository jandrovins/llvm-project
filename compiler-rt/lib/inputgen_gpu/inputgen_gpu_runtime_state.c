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
                                               Factory, (uint32_t)ThreadIndex));
}

// A callback only runs after __ig_prepare_thread succeeded for this thread, so
// the factory is set and the hardware IDs match it.
static InputGenGPUFactoryHeader *currentFactory(void) {
  return (InputGenGPUFactoryHeader *)(uintptr_t)FactoryContextBits;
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

static InputGenGPUFactoryPointerRelation *
relationTable(InputGenGPUFactorySliceHeader *Slice) {
  return (InputGenGPUFactoryPointerRelation *)(Slice + 1);
}

// Resolve a logical object index to its deterministic fixed slot.
static char *getObject(const InputGenGPUFactoryHeader *Factory,
                       InputGenGPUFactorySliceHeader *Slice,
                       uint32_t ObjectIndex) {
  return (char *)Slice + inputgenGPUObjectOffset(Factory, ObjectIndex);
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
    __builtin_memset(
        Slice, 0, inputgenGPUObjectOffset(Factory, Factory->ObjectsPerThread));
    Slice->ArgumentBytes = ArgumentBytes;
    Slice->ObjectCount = 1;
  }
  // Mark the slice as reached in both modes, so that the host rejects a slice
  // no thread prepared instead of reading its empty result as success.
  Slice->Magic = INPUTGEN_GPU_FACTORY_SLICE_MAGIC;
  Slice->Version = INPUTGEN_GPU_FACTORY_VERSION;
  Slice->SliceIndex = (uint32_t)ThreadIndex;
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
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = sliceAt(Factory, threadIndex(Factory));
  Slice->ResultBits = Bits;
  Slice->ResultSize = Size;
}

int32_t __ig_error_pending(void) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  return sliceAt(Factory, threadIndex(Factory))->Error !=
         INPUTGEN_GPU_FACTORY_ERROR_NONE;
}

static uint64_t generatedBits(int32_t TypeId, int64_t Size, int *IsValid) {
  // Fabricate the deterministic scalar value used for unseen generated input.
  *IsValid = 1;
  if (TypeId == INPUTGEN_GPU_VALUE_INTEGER)
    return 9;
  if (TypeId == INPUTGEN_GPU_VALUE_FLOAT && Size == 4)
    return 0x41100000ULL;
  if (TypeId == INPUTGEN_GPU_VALUE_DOUBLE && Size == 8)
    return 0x4022000000000000ULL;
  *IsValid = 0;
  return 0;
}

// Only generic addresses in this thread's slice belong to the factory. Any
// other access is left alone.
static int inSlice(const InputGenGPUFactoryHeader *Factory,
                   const InputGenGPUFactorySliceHeader *Slice, void *Pointer,
                   int32_t PointerAS) {
  return PointerAS == 0 &&
         (uintptr_t)Pointer - (uintptr_t)Slice <
             inputgenGPUObjectOffset(Factory, Factory->ObjectsPerThread);
}

// Resolve an address in the slice to a live object's data. Slots are fixed, so
// the address gives the object and the offset within it. Returns null for
// anything else in the slice: the header, the relation table, an unallocated
// slot, an object's mask or saved region, or a misaligned or overlong access.
static char *findObject(const InputGenGPUFactoryHeader *Factory,
                        InputGenGPUFactorySliceHeader *Slice, void *Pointer,
                        int64_t Size, int64_t Alignment, uint32_t *ObjectIndex,
                        uint32_t *OffsetOut) {
  uint64_t Address = (uintptr_t)Pointer - (uintptr_t)Slice;
  uint64_t Storage = inputgenGPUObjectOffset(Factory, 0);
  if (Address < Storage)
    return 0;
  uint64_t SlotBytes = 3 * Factory->ObjectBytes;
  uint64_t Index = (Address - Storage) / SlotBytes;
  if (Index >= Slice->ObjectCount)
    return 0;
  uint64_t Offset = (Address - Storage) % SlotBytes;
  uint64_t Capacity = Index == 0 ? Slice->ArgumentBytes : Factory->ObjectBytes;
  if (Offset > Capacity || (uint64_t)Size > Capacity - Offset ||
      ((uintptr_t)Pointer & ((uintptr_t)Alignment - 1)) != 0)
    return 0;
  *ObjectIndex = (uint32_t)Index;
  *OffsetOut = (uint32_t)Offset;
  return getObject(Factory, Slice, (uint32_t)Index);
}

static InputGenGPUFactoryPointerRelation *
findRelation(InputGenGPUFactorySliceHeader *Slice, uint32_t Owner,
             uint32_t Offset) {
  // Find the target object already assigned to this pointer slot.
  InputGenGPUFactoryPointerRelation *Relations = relationTable(Slice);
  for (uint32_t I = 0; I < Slice->RelationCount; ++I)
    if (Relations[I].OwnerObject == Owner && Relations[I].SlotOffset == Offset)
      return &Relations[I];
  return 0;
}

void *__ig_pre_load(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                    int64_t Alignment, int32_t ValueTypeId) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = sliceAt(Factory, threadIndex(Factory));
  if (!inSlice(Factory, Slice, Pointer, PointerAS))
    return Pointer;
  uint32_t Owner = 0, Offset = 0;
  char *Object = findObject(Factory, Slice, Pointer, ValueSize, Alignment,
                            &Owner, &Offset);
  if (!Object)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS);

  unsigned char *Mask = (unsigned char *)(Object + Factory->ObjectBytes);
  if (ValueTypeId == INPUTGEN_GPU_VALUE_POINTER) {
    // Pointer slots record object relationships, never a serialized address.
    if (ValueSize != (int64_t)sizeof(void *))
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
    InputGenGPUFactoryPointerRelation *Relation =
        findRelation(Slice, Owner, Offset);
    if (!Relation) {
      // Generation reserves the target object; replay requires its relation.
      if (Factory->Mode != INPUTGEN_MODE_GENERATE)
        return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
      if (Slice->ObjectCount >= Factory->ObjectsPerThread)
        return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_CAPACITY);
      Relation = &relationTable(Slice)[Slice->RelationCount++];
      Relation->OwnerObject = Owner;
      Relation->SlotOffset = Offset;
      Relation->TargetObject = Slice->ObjectCount++;
      Relation->TargetOffset = 0;
    }
    *(void **)(Object + Offset) =
        getObject(Factory, Slice, Relation->TargetObject) +
        Relation->TargetOffset;
    for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I)
      Mask[Offset + I] |= INPUTGEN_GPU_MASK_READ | INPUTGEN_GPU_MASK_POINTER;
    return Object + Offset;
  }

  int IsValid = 0;
  uint64_t Bits = generatedBits(ValueTypeId, ValueSize, &IsValid);
  if (!IsValid)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I) {
    unsigned char State = Mask[Offset + I];
    if (State & (INPUTGEN_GPU_MASK_READ | INPUTGEN_GPU_MASK_WRITTEN))
      continue;
    if (Factory->Mode == INPUTGEN_MODE_REPLAY)
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
    // First reads become input; a prior write supplies the current value.
    Object[Offset + I] = (char)(Bits >> (I * 8));
    Mask[Offset + I] = State | INPUTGEN_GPU_MASK_READ;
  }
  return Object + Offset;
}

void *__ig_pre_store(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                     int64_t Alignment, int32_t ValueTypeId) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUFactorySliceHeader *Slice = sliceAt(Factory, threadIndex(Factory));
  if (!inSlice(Factory, Slice, Pointer, PointerAS))
    return Pointer;
  uint32_t Owner = 0, Offset = 0;
  char *Object = findObject(Factory, Slice, Pointer, ValueSize, Alignment,
                            &Owner, &Offset);
  if (!Object)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  unsigned char *Mask = (unsigned char *)(Object + Factory->ObjectBytes);
  char *Saved = (char *)(Mask + Factory->ObjectBytes);
  // Preserve input before its first overwrite so serialization keeps the read.
  for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I) {
    unsigned char State = Mask[Offset + I];
    if ((State & INPUTGEN_GPU_MASK_READ) &&
        !(State & INPUTGEN_GPU_MASK_WRITTEN))
      Saved[Offset + I] = Object[Offset + I];
    Mask[Offset + I] = State | INPUTGEN_GPU_MASK_WRITTEN;
  }
  return Object + Offset;
}
