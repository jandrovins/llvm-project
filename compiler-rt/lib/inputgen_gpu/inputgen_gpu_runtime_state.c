//===-- InputGen GPU Runtime State ---------------------------------------===//

#include "inputgen_gpu_runtime_internal.h"

// Keep the launch-wide context word in AS1, a device-global address space on
// the supported targets, and derive each GPU thread's slice from its hardware
// IDs. User-visible pointers are generic AS0 addresses into the fixed slice.
static __attribute__((address_space(1))) uint64_t FactoryContextBits;

// Everything a callback needs about the current GPU thread's slice, resolved
// once on entry. Deriving the layout here rather than at each use keeps the
// object-scan loop in findObject from recomputing it per object.
typedef struct {
  InputGenGPUFactoryHeader *Factory;
  InputGenGPUFactorySliceHeader *Slice;
  InputGenGPUFactoryLayout Layout;
} SliceContext;

// Resolve the factory, its layout, and this GPU thread's slice. Returns 0 and
// leaves *Ctx unusable when the geometry or the hardware IDs do not match.
static int resolveContext(InputGenGPUFactoryHeader *Factory, SliceContext *Ctx,
                          uint64_t *ThreadIndex) {
  // The header stores the already-multiplied thread count, so pass it as the
  // team count against a single thread per team; only the product matters to
  // the layout.
  if (!Factory ||
      !inputgenGPUComputeLayout(Factory->NumGPUThreads, 1, Factory->ObjectBytes,
                                Factory->ObjectsPerThread, &Ctx->Layout))
    return 0;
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
  // Map the hardware workgroup/workitem pair to this GPU thread's slice.
  if (WorkitemIndex >= Factory->ThreadsPerTeam)
    return 0;
  uint64_t Index = WorkgroupIndex * Factory->ThreadsPerTeam + WorkitemIndex;
  if (Index >= Factory->NumGPUThreads)
    return 0;
  if (ThreadIndex)
    *ThreadIndex = Index;
  Ctx->Factory = Factory;
  Ctx->Slice = (InputGenGPUFactorySliceHeader *)((char *)Factory +
                                                 inputgenGPUSliceOffset(
                                                     &Ctx->Layout,
                                                     (uint32_t)Index));
  return 1;
}

// A callback only runs after __ig_prepare_thread succeeded for this thread, so
// its context always resolves.
static void currentContext(SliceContext *Ctx) {
  resolveContext((InputGenGPUFactoryHeader *)(uintptr_t)FactoryContextBits, Ctx,
                 0);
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
relationTable(const SliceContext *Ctx) {
  return (InputGenGPUFactoryPointerRelation *)((char *)Ctx->Slice +
                                               Ctx->Layout.RelationTableOffset);
}

static uint64_t objectCapacity(const SliceContext *Ctx, uint32_t ObjectIndex) {
  return ObjectIndex == 0 ? Ctx->Slice->ArgumentBytes : Ctx->Layout.ObjectBytes;
}

// Resolve a logical object index to its deterministic fixed slot.
static char *getObject(const SliceContext *Ctx, uint32_t ObjectIndex) {
  return (char *)Ctx->Slice +
         inputgenGPUObjectOffset(&Ctx->Layout, ObjectIndex);
}

void *__ig_prepare_thread(void *Context, uint64_t ArgumentBytes) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  SliceContext Ctx;
  uint64_t ThreadIndex = 0;
  if (!Factory || Factory->Magic != INPUTGEN_GPU_FACTORY_SLICE_MAGIC ||
      Factory->Version != INPUTGEN_GPU_FACTORY_VERSION ||
      ArgumentBytes > Factory->ObjectBytes ||
      !resolveContext(Factory, &Ctx, &ThreadIndex))
    return 0;
  FactoryContextBits = (uint64_t)(uintptr_t)Factory;
  InputGenGPUFactorySliceHeader *Slice = Ctx.Slice;

  if (Factory->Mode == INPUTGEN_MODE_GENERATE) {
    // Initialize tables and object zero; pointer loads allocate later objects.
    __builtin_memset(Slice, 0, Ctx.Layout.SliceBytes);
    Slice->Magic = INPUTGEN_GPU_FACTORY_SLICE_MAGIC;
    Slice->Version = INPUTGEN_GPU_FACTORY_VERSION;
    Slice->SliceIndex = (uint32_t)ThreadIndex;
    Slice->ArgumentBytes = ArgumentBytes;
    Slice->ObjectCount = 1;
  } else if (Slice->ArgumentBytes != ArgumentBytes) {
    // The host rebuilt this slice from a validated record, so the one thing
    // left to check is that this image is the function that was recorded.
    fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_LAYOUT);
    return 0;
  }
  return getObject(&Ctx, 0);
}

void __ig_store_result(uint64_t Bits, uint32_t Size) {
  // Keep each user-function return value in its owning GPU thread's slice.
  SliceContext Ctx;
  currentContext(&Ctx);
  Ctx.Slice->ResultBits = Bits;
  Ctx.Slice->ResultSize = Size;
}

int32_t __ig_error_pending(void) {
  SliceContext Ctx;
  currentContext(&Ctx);
  return Ctx.Slice->Error != INPUTGEN_GPU_FACTORY_ERROR_NONE;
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

static char *findObject(const SliceContext *Ctx, void *Pointer,
                        int32_t PointerAS, int64_t Size, int64_t Alignment,
                        uint32_t *ObjectIndex, uint32_t *OffsetOut,
                        int *IsFactoryAddress) {
  // Resolve a real AS0 address against allocated object-data ranges in the
  // current GPU thread's fixed slice. External addresses pass through.
  InputGenGPUFactorySliceHeader *Slice = Ctx->Slice;
  *IsFactoryAddress = 0;
  if (PointerAS != 0)
    return 0;

  // Every object slot lies within this thread's slice, so an address outside
  // the slice cannot match one below. Leaving here keeps an ordinary access to
  // non-factory memory off the object scan entirely.
  uintptr_t Address = (uintptr_t)Pointer;
  uintptr_t SliceBegin = (uintptr_t)Slice;
  if (Address < SliceBegin || Address - SliceBegin >= Ctx->Layout.SliceBytes)
    return 0;
  *IsFactoryAddress = 1;

  for (uint32_t Index = 0; Index < Slice->ObjectCount; ++Index) {
    char *Data = getObject(Ctx, Index);
    uintptr_t DataAddress = (uintptr_t)Data;
    if (Address < DataAddress)
      continue;
    uint64_t Capacity = objectCapacity(Ctx, Index);
    uint64_t Offset = Address - DataAddress;
    if (Offset > Capacity || (uint64_t)Size > Capacity - Offset)
      continue;
    if ((Address & ((uintptr_t)Alignment - 1)) != 0) {
      fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
      return 0;
    }
    *ObjectIndex = Index;
    *OffsetOut = (uint32_t)Offset;
    return Data;
  }

  // In the slice but not in any object's data range: the slice header, a
  // table, an unallocated slot, or an object's mask or saved region.
  fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_ACCESS);
  return 0;
}

static InputGenGPUFactoryPointerRelation *
findRelation(const SliceContext *Ctx, uint32_t Owner, uint32_t Offset) {
  // Find the target object already assigned to this pointer slot.
  InputGenGPUFactoryPointerRelation *Relations = relationTable(Ctx);
  for (uint32_t I = 0; I < Ctx->Slice->RelationCount; ++I)
    if (Relations[I].OwnerObject == Owner && Relations[I].SlotOffset == Offset)
      return &Relations[I];
  return 0;
}

void *__ig_pre_load(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                    int64_t Alignment, int32_t ValueTypeId) {
  SliceContext Ctx;
  currentContext(&Ctx);
  InputGenGPUFactorySliceHeader *Slice = Ctx.Slice;
  uint32_t Owner = 0, Offset = 0;
  int IsFactoryAddress = 0;
  char *Object = findObject(&Ctx, Pointer, PointerAS, ValueSize, Alignment,
                            &Owner, &Offset, &IsFactoryAddress);
  if (!Object)
    return IsFactoryAddress ? (void *)&Slice->ErrorScratch : Pointer;

  char *Data = Object;
  unsigned char *Mask = (unsigned char *)(Data + Ctx.Layout.ObjectBytes);
  if (ValueTypeId == INPUTGEN_GPU_VALUE_POINTER) {
    // Pointer slots record object relationships, never a serialized address.
    if (ValueSize != (int64_t)sizeof(void *))
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
    InputGenGPUFactoryPointerRelation *Relation =
        findRelation(&Ctx, Owner, Offset);
    if (!Relation) {
      // Generation reserves the target object; replay requires its relation.
      if (Ctx.Factory->Mode != INPUTGEN_MODE_GENERATE)
        return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
      if (Slice->ObjectCount >= Ctx.Layout.ObjectsPerThread)
        return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_CAPACITY);
      Relation = &relationTable(&Ctx)[Slice->RelationCount++];
      Relation->OwnerObject = Owner;
      Relation->SlotOffset = Offset;
      Relation->TargetObject = Slice->ObjectCount++;
      Relation->TargetOffset = 0;
    }
    *(void **)(Data + Offset) =
        getObject(&Ctx, Relation->TargetObject) + Relation->TargetOffset;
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
    if (Ctx.Factory->Mode == INPUTGEN_MODE_REPLAY)
      return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_REPLAY);
    // First reads become input; a prior write supplies the current value.
    Data[Offset + I] = (char)(Bits >> (I * 8));
    Mask[Offset + I] = State | INPUTGEN_GPU_MASK_READ;
  }
  return Object + Offset;
}

void *__ig_pre_store(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                     int64_t Alignment, int32_t ValueTypeId) {
  SliceContext Ctx;
  currentContext(&Ctx);
  InputGenGPUFactorySliceHeader *Slice = Ctx.Slice;
  if (ValueTypeId == INPUTGEN_GPU_VALUE_POINTER)
    return fail(Slice, INPUTGEN_GPU_FACTORY_ERROR_TYPE);
  uint32_t Owner = 0, Offset = 0;
  int IsFactoryAddress = 0;
  char *Object = findObject(&Ctx, Pointer, PointerAS, ValueSize, Alignment,
                            &Owner, &Offset, &IsFactoryAddress);
  if (!Object)
    return IsFactoryAddress ? (void *)&Slice->ErrorScratch : Pointer;
  char *Data = Object;
  unsigned char *Mask = (unsigned char *)(Data + Ctx.Layout.ObjectBytes);
  char *Saved = (char *)(Mask + Ctx.Layout.ObjectBytes);
  // Preserve input before its first overwrite so serialization keeps the read.
  for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I) {
    unsigned char State = Mask[Offset + I];
    if ((State & INPUTGEN_GPU_MASK_READ) &&
        !(State & INPUTGEN_GPU_MASK_WRITTEN))
      Saved[Offset + I] = Data[Offset + I];
    Mask[Offset + I] = State | INPUTGEN_GPU_MASK_WRITTEN;
  }
  return Object + Offset;
}
