//===-- inputgen_gpu_runtime_state.c - InputGen GPU device runtime --------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// The callbacks the instrumented program calls on the GPU. Every thread of a
// launch shares the factory's objects; the callbacks check every access to
// them. An access whose bytes are all decided is served without a lock, since
// a decided byte never changes; an access that touches an unseen byte, which
// decides it, takes one launch-wide lock.
//
//===----------------------------------------------------------------------===//

#include "inputgen_gpu_runtime_internal.h"
#include "inputgen_gpu_value_draw.h"

// Keep the launch-wide context word in AS1, a device-global address space on
// the supported targets. The program sees tokens for factory objects
// (generate and checked replay) or real addresses into the pool (native
// replay).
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
// The image's by-value slots (INPUTGEN_GPU_BYVAL_SLOTS_NAME), which every
// thread of the generate image hands over before anything else.
static __attribute__((address_space(1))) uint64_t ByValSlotsBits;
static __attribute__((address_space(1))) uint32_t ByValSlotCount;

// Map this GPU thread's hardware IDs to its index, giving NumGPUThreads or
// more when they do not match the factory.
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

// The lanes of this thread's warp or wavefront that run this call with it, and
// its own lane number. Host builds of the runtime (the tests) define the target
// macros without being a GPU, so they take the real builtins only when the
// compiler itself targets the GPU (__PTX__, __AMDGPU__); a test may supply its
// own lanes.
#if defined(INPUTGEN_GPU_TEST_LANES)
uint64_t inputgen_test_active_lanes(void);
uint32_t inputgen_test_lane_id(void);
#endif
static uint64_t activeLanes(void) {
#if defined(INPUTGEN_GPU_TEST_LANES)
  return inputgen_test_active_lanes();
#elif defined(__AMDGCN__) && defined(__AMDGPU__)
  return __builtin_amdgcn_read_exec();
#elif defined(__NVPTX__) && defined(__PTX__)
  return __nvvm_activemask();
#else
  return 1;
#endif
}

// Make the lanes in Lanes, this one among them, rejoin before going on: where
// lanes run independently (NVIDIA from Volta on), the lanes that took turns
// otherwise leave the turn loop one by one, and the program's own access after
// the callback, which the instrumented image runs on the address the callback
// gave, runs in an order the program's own code would not run it in. On
// hardware that runs a warp or wavefront in lockstep they rejoin anyway.
static void rejoinLanes(uint64_t Lanes) {
#if defined(INPUTGEN_GPU_TEST_LANES)
  (void)Lanes;
#elif defined(__NVPTX__) && defined(__PTX__)
  __nvvm_bar_warp_sync((uint32_t)Lanes);
#else
  (void)Lanes;
#endif
}

static uint32_t laneId(void) {
#if defined(INPUTGEN_GPU_TEST_LANES)
  return inputgen_test_lane_id();
#elif defined(__AMDGCN__) && defined(__AMDGPU__)
  return __builtin_amdgcn_mbcnt_hi(~0u, __builtin_amdgcn_mbcnt_lo(~0u, 0u));
#elif defined(__NVPTX__) && defined(__PTX__)
  return __nvvm_read_ptx_sreg_laneid();
#else
  return 0;
#endif
}

// Device-global memory, where the lock word lives, in the global address space
// on the GPU.
#if (defined(__AMDGCN__) && defined(__AMDGPU__)) ||                            \
    (defined(__NVPTX__) && defined(__PTX__))
#define INPUTGEN_GPU_GLOBAL __attribute__((address_space(1)))
#else
#define INPUTGEN_GPU_GLOBAL
#endif

static InputGenGPULaunchState *launchState(InputGenGPUFactoryHeader *Factory) {
  return (InputGenGPULaunchState *)((char *)Factory +
                                    inputgenGPULaunchStateOffset());
}

// The words other threads read without the lock are accessed atomically at
// device scope. A byte of an object's mask is written under the lock, after the
// byte's data and saved input and with release, so a reader that sees the byte
// decided sees what it was decided with. Live and ObjectCount are written with
// release too, so a reader that sees a row's Live set sees the row.
// A host test may stop a thread at the points where a first touch publishes its
// bytes, to make the interleaving it wants: after the data and saved input are
// written (0), after the target's Live is set (1), after the marks (2); see a
// thread fail to take the lock (3); and stop a fill between checking its range
// and writing it, outside the lock (4).
#if defined(INPUTGEN_GPU_TEST_HOOKS)
void inputgen_test_hook(int Point);
#define INPUTGEN_TEST_HOOK(Point) inputgen_test_hook(Point)
#else
#define INPUTGEN_TEST_HOOK(Point) ((void)0)
#endif

// Marks are read and written a whole aligned 64-bit word at a time, with
// device-scope atomics on the word's global address, never a byte at a time:
// the PTX memory model does not order atomics of different sizes on the same
// bytes. A piece and the mask region start on 16 bytes, so the mark of the
// byte at Mask is byte Mask % 8 of the word at Mask rounded down to 8, least
// significant first, on both targets and on the host.
typedef INPUTGEN_GPU_GLOBAL uint64_t MarkWord;

static MarkWord *markWord(uintptr_t Address) {
  return (MarkWord *)(unsigned char *)(Address & ~(uintptr_t)7);
}

static uint64_t loadMarkWord(uintptr_t Address) {
  return __scoped_atomic_load_n(markWord(Address), __ATOMIC_ACQUIRE,
                                __MEMORY_SCOPE_DEVICE);
}

// The marks of a run of bytes, read in order: each word is loaded once, with
// acquire, so that the data and saved input of a decided byte are in place.
typedef struct MarkReader {
  uintptr_t Word;
  uint64_t Value;
} MarkReader;

static MarkReader markReader(void) {
  MarkReader Reader = {1, 0};
  return Reader;
}

static unsigned char readMark(MarkReader *Reader, const unsigned char *Mask) {
  uintptr_t Address = (uintptr_t)Mask;
  if ((Address & ~(uintptr_t)7) != Reader->Word) {
    Reader->Word = Address & ~(uintptr_t)7;
    Reader->Value = loadMarkWord(Address);
  }
  return (unsigned char)(Reader->Value >> (Address % 8 * 8));
}

// Mark changes gathered word by word and applied with one release xor per
// word, after the data and saved input they publish: a byte the thread owns
// changes from its old state to its new one, and no other byte of the word
// changes, whoever owns it.
typedef struct MarkWriter {
  uintptr_t Word;
  uint64_t Bits;
} MarkWriter;

static MarkWriter markWriter(void) {
  MarkWriter Writer = {1, 0};
  return Writer;
}

static void flushMarks(MarkWriter *Writer) {
  if (Writer->Bits)
    __scoped_atomic_fetch_xor(markWord(Writer->Word), Writer->Bits,
                              __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  Writer->Bits = 0;
}

static void changeMark(MarkWriter *Writer, const unsigned char *Mask,
                       unsigned char From, unsigned char To) {
  uintptr_t Address = (uintptr_t)Mask;
  if ((Address & ~(uintptr_t)7) != Writer->Word) {
    flushMarks(Writer);
    Writer->Word = Address & ~(uintptr_t)7;
  }
  Writer->Bits |= (uint64_t)(unsigned char)(From ^ To) << (Address % 8 * 8);
}

// The bytes, 0xff each, of the word at Word that lie in [Begin, End).
static uint64_t wordBytes(uintptr_t Word, uintptr_t Begin, uintptr_t End) {
  uint64_t Bytes = 0;
  for (unsigned K = 0; K < 8; ++K)
    if (Word + K >= Begin && Word + K < End)
      Bytes |= (uint64_t)0xff << (8 * K);
  return Bytes;
}

// Those of Bytes whose mark in Value is State.
static uint64_t bytesIn(uint64_t Value, uint64_t Bytes, unsigned char State) {
  uint64_t In = 0;
  for (unsigned K = 0; K < 8; ++K)
    if ((Bytes >> (8 * K) & 0xff) && (unsigned char)(Value >> (8 * K)) == State)
      In |= (uint64_t)0xff << (8 * K);
  return In;
}

// State in each of Bytes.
static uint64_t marksOf(uint64_t Bytes, unsigned char State) {
  return Bytes & (0x0101010101010101ull * State);
}

// One attempt to claim Unseen, unseen bytes of the word at Word whose marks
// were Value: a strong compare-and-swap, acquire and release at device scope,
// which fails if any byte of the word changed since.
static int claimWord(uintptr_t Word, uint64_t Value, uint64_t Unseen) {
  return __scoped_atomic_compare_exchange_n(
      markWord(Word), &Value, Value | marksOf(Unseen, INPUTGEN_GPU_BYTE_CLAIMED),
      0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

// Under the lock: claim every unseen byte of the Size marks at Mask, except
// those Skip marks (a by-value slot's own bytes), word by word in order. A
// byte another thread claimed is one an unlocked access is deciding: only the
// lock's holder claims under the lock, and an unlocked owner never waits, so
// the holder waits for it to publish or give the byte back. Afterwards the
// range's CLAIMED bytes, outside Skip, are exactly the holder's: no one claims
// a decided byte, and the holder visits each word once.
static void claimRange(const unsigned char *Mask, uint64_t Size,
                       const unsigned char *Skip) {
  uintptr_t Begin = (uintptr_t)Mask, End = Begin + Size;
  for (uintptr_t Word = Begin & ~(uintptr_t)7; Word < End; Word += 8) {
    uint64_t Bytes = wordBytes(Word, Begin, End);
    if (Skip)
      for (unsigned K = 0; K < 8; ++K)
        if (Bytes >> (8 * K) & 0xff && Skip[Word + K - Begin])
          Bytes &= ~((uint64_t)0xff << (8 * K));
    for (;;) {
      uint64_t Value = loadMarkWord(Word);
      if (bytesIn(Value, Bytes, INPUTGEN_GPU_BYTE_CLAIMED)) {
        INPUTGEN_TEST_HOOK(3);
        continue;
      }
      uint64_t Unseen = bytesIn(Value, Bytes, INPUTGEN_GPU_BYTE_UNSEEN);
      if (!Unseen || claimWord(Word, Value, Unseen))
        break;
    }
  }
}

// Change every CLAIMED byte of the Size marks at Mask, outside Skip, which
// claimRange made the holder's, to To, with one release xor per word, after
// the bytes' data and saved input: To is their decided state, or UNSEEN to give
// them back. No other byte of a word changes, whoever owns it. Byte by byte
// through MarkWriter: computing each word's owned bytes from the word itself,
// as claimRange computes its unseen ones, raised the generate kernel's
// registers by 4 to 12.
static void settleRange(const unsigned char *Mask, uint64_t Size,
                        const unsigned char *Skip, unsigned char To) {
  MarkReader Reader = markReader();
  MarkWriter Writer = markWriter();
  for (uint64_t I = 0; I < Size; ++I)
    if (!(Skip && Skip[I]) &&
        readMark(&Reader, &Mask[I]) == INPUTGEN_GPU_BYTE_CLAIMED)
      changeMark(&Writer, &Mask[I], INPUTGEN_GPU_BYTE_CLAIMED, To);
  flushMarks(&Writer);
}

static void publishLive(InputGenGPUFactoryPointerRelation *Row) {
  __scoped_atomic_store_n(&Row->Live, 1u, __ATOMIC_RELEASE,
                          __MEMORY_SCOPE_DEVICE);
}

static InputGenGPUResultSlot *slotAt(InputGenGPUFactoryHeader *Factory,
                                     uint64_t ThreadIndex) {
  return (InputGenGPUResultSlot *)((char *)Factory +
                                   inputgenGPUResultOffset(
                                       (uint32_t)ThreadIndex));
}

static InputGenGPUFactoryPointerRelation *
tableOf(InputGenGPUFactoryHeader *Factory) {
  return (InputGenGPUFactoryPointerRelation *)((char *)Factory +
                                               inputgenGPUTableOffset(
                                                   Factory->NumGPUThreads));
}

// A callback only runs after __ig_prepare_thread succeeded for this thread, so
// the factory is set and the hardware IDs match it.
static InputGenGPUFactoryHeader *currentFactory(void) {
  return (InputGenGPUFactoryHeader *)(uintptr_t)__atomic_load_n(
      &FactoryContextBits, __ATOMIC_RELAXED);
}

// Record the launch's first error, with the thread that reported it, so the
// launcher reports the original failure, and give back Result for the caller
// to return. A callback returns its pointer unchanged even after an error: the
// check the pass puts before the access stops the function first, so the
// access never runs. Once the word is set, every thread stops at its next
// check.
static int report(InputGenGPUFactoryHeader *Factory, uint32_t Error) {
  uint64_t Expected = 0;
  uint64_t Word = threadIndex(Factory) << 32 | Error;
  return __scoped_atomic_compare_exchange_n(
      &launchState(Factory)->ErrorWord, &Expected, Word, 0, __ATOMIC_RELAXED,
      __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
}

static void *fail(InputGenGPUFactoryHeader *Factory, uint32_t Error,
                  void *Result) {
  report(Factory, Error);
  return Result;
}

// Error 8, and why, which only the thread whose error is the launch's first
// writes, so that the host reads the reason of the error it reports.
static void failPool(InputGenGPUFactoryHeader *Factory, uint32_t Why) {
  if (report(Factory, INPUTGEN_GPU_FACTORY_ERROR_POOL))
    launchState(Factory)->PoolFailure = Why;
}

// The pool's data region.
static char *poolOf(InputGenGPUFactoryHeader *Factory) {
  return (char *)Factory +
         inputgenGPUPoolOffset(Factory->NumGPUThreads, Factory->MaxObjects);
}

// The piece table's row of object Index > 0.
static InputGenGPUObjectPieces *
piecesOf(InputGenGPUFactoryHeader *Factory, uint32_t Index) {
  return (InputGenGPUObjectPieces *)((char *)Factory +
                                     inputgenGPUPieceTableOffset(
                                         Factory->NumGPUThreads,
                                         Factory->MaxObjects)) +
         (Index - 1);
}

// The bytes object Index > 0 holds: the end of its last piece, loaded with
// acquire, so that the bases of the pieces below it are in place.
static uint64_t objectEnd(InputGenGPUFactoryHeader *Factory,
                          uint32_t Index) {
  return (uint64_t)__scoped_atomic_load_n(&piecesOf(Factory, Index)->End,
                                          __ATOMIC_ACQUIRE,
                                          __MEMORY_SCOPE_DEVICE) *
         16;
}

// The real address of Offset in object Index, which holds it: object zero's
// bytes start the pool, another object's are in the piece holding Offset.
static char *objectAddress(InputGenGPUFactoryHeader *Factory,
                           uint32_t Index, uint64_t Offset) {
  if (!Index)
    return poolOf(Factory) + Offset;
  const InputGenGPUObjectPieces *Row = piecesOf(Factory, Index);
  uint64_t Start;
  uint32_t Piece = inputgenGPUPieceOf((uint64_t)Row->First * 16, Offset, &Start);
  uint64_t Base = __scoped_atomic_load_n(&Row->Bases[Piece], __ATOMIC_RELAXED,
                                         __MEMORY_SCOPE_DEVICE);
  return poolOf(Factory) + Base * 16 + (Offset - Start);
}

// The bytes piece Piece of an object of first capacity First holds when whole.
static uint64_t pieceBytes(uint64_t First, uint32_t Piece) {
  return Piece ? First << (Piece - 1) : First;
}

// Whether the pieces from the one holding Offset to the one holding Last, of
// object Index > 0, lie next to each other in the pool, as an object's pieces
// usually do when nothing else took the pool between them. Every piece but the
// object's last is whole. Out of line: only an access across a piece boundary
// asks.
static __attribute__((noinline)) int
piecesAdjacent(InputGenGPUFactoryHeader *Factory, uint32_t Index,
               uint64_t Offset, uint64_t Last) {
  const InputGenGPUObjectPieces *Row = piecesOf(Factory, Index);
  uint64_t First = (uint64_t)Row->First * 16, Start;
  uint32_t Piece = inputgenGPUPieceOf(First, Offset, &Start);
  uint32_t Final = inputgenGPUPieceOf(First, Last, &Start);
  for (; Piece < Final; ++Piece)
    if ((uint64_t)__scoped_atomic_load_n(&Row->Bases[Piece], __ATOMIC_RELAXED,
                                         __MEMORY_SCOPE_DEVICE) *
                16 +
            pieceBytes(First, Piece) !=
        (uint64_t)__scoped_atomic_load_n(&Row->Bases[Piece + 1],
                                         __ATOMIC_RELAXED,
                                         __MEMORY_SCOPE_DEVICE) *
            16)
      return 0;
  return 1;
}

// Whether the Size > 0 bytes at Offset of object Index > 0, which holds them,
// are one run of the pool: in one piece, or in pieces next to each other there.
static int isContiguous(InputGenGPUFactoryHeader *Factory, uint32_t Index,
                        uint64_t Offset, uint64_t Size) {
  uint64_t First = (uint64_t)piecesOf(Factory, Index)->First * 16, Start;
  uint32_t Piece = inputgenGPUPieceOf(First, Offset, &Start);
  if (Offset - Start + Size <= pieceBytes(First, Piece))
    return 1;
  return piecesAdjacent(Factory, Index, Offset, Offset + Size - 1);
}

// This GPU thread's result slot, or null when the factory is of another
// version or the thread's hardware IDs are outside its geometry.
static InputGenGPUResultSlot *findSlot(InputGenGPUFactoryHeader *Factory) {
  if (Factory->Version != INPUTGEN_GPU_FACTORY_VERSION)
    return 0;
  uint64_t ThreadIndex = threadIndex(Factory);
  if (ThreadIndex >= Factory->NumGPUThreads)
    return 0;
  return slotAt(Factory, ThreadIndex);
}

// Mark the slot as reached by its thread and give object zero. The first
// thread of a generation sets the launch's argument size; every thread checks
// that it is its own, and that the arguments fit object zero's reservation.
// On replay the host set it from a validated record, so what is left to check
// is that this image is the function that was recorded.
static void *prepareSlot(InputGenGPUFactoryHeader *Factory,
                         InputGenGPUResultSlot *Slot, uint64_t ArgumentBytes) {
  Slot->Prepared = 1;
  InputGenGPULaunchState *Launch = launchState(Factory);
  uint64_t Unset = UINT64_MAX;
  __scoped_atomic_compare_exchange_n(&Launch->ArgumentBytes, &Unset,
                                     ArgumentBytes, 0, __ATOMIC_RELAXED,
                                     __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
  if (ArgumentBytes > Factory->ArgumentReservation ||
      __scoped_atomic_load_n(&Launch->ArgumentBytes, __ATOMIC_RELAXED,
                             __MEMORY_SCOPE_DEVICE) != ArgumentBytes)
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_LAYOUT, 0);
  return objectAddress(Factory, 0, 0);
}

// Only its address is used. Without loader_uninitialized C gives it a zero
// initializer, which the AMDGPU backend rejects for shared memory.
#if defined(__NVPTX__) || defined(__AMDGCN__)
static __attribute__((address_space(3), loader_uninitialized)) int SharedProbe;
#endif

// Whether a generic address of this thread's local or shared memory carries the
// token tag, which the documented address ranges rule out (see the layout in
// inputgen_gpu_runtime_internal.h): a guard against a target that breaks them.
static int addressesCarryTag(void) {
#if defined(INPUTGEN_GPU_TEST_ADDRESSES_CARRY_TAG)
  // A host test stands in for a target that breaks the documented ranges.
  return 1;
#elif defined(__NVPTX__) || defined(__AMDGCN__)
  volatile int Local = 0;
  uint64_t LocalBits = (uint64_t)(uintptr_t)&Local;
  uint64_t SharedBits = (uint64_t)(uintptr_t)(int *)&SharedProbe;
  return inputgenGPUHasPointerTag(LocalBits) ||
         inputgenGPUHasPointerTag(SharedBits);
#else
  return 0;
#endif
}

void *__ig_prepare_thread(void *Context, uint64_t ArgumentBytes) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  InputGenGPUResultSlot *Slot = findSlot(Factory);
  if (!Slot)
    return 0;
  __atomic_store_n(&FactoryContextBits, (uint64_t)(uintptr_t)Factory,
                   __ATOMIC_RELAXED);
  // The host zeroed the factory and set up the launch state; a thread starting
  // late must not touch what earlier threads already wrote.
  if (!prepareSlot(Factory, Slot, ArgumentBytes))
    return 0;
  if (addressesCarryTag())
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_LAYOUT, 0);
  // The program gets object zero's token; the callbacks give real addresses.
  return (void *)(uintptr_t)inputgenGPUEncodePointer(0, 0);
}

void __ig_store_result(uint64_t Low, uint64_t High, uint32_t Kind) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  InputGenGPUResultSlot *Slot = slotAt(Factory, threadIndex(Factory));
  Slot->ResultBits[0] = Low;
  Slot->ResultBits[1] = High;
  Slot->ResultKind = Kind;
}

int32_t __ig_error_pending(void) {
  return __scoped_atomic_load_n(&launchState(currentFactory())->ErrorWord,
                                __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) != 0;
}

// Only addresses in the factory are checked, from its header to the end of its
// pool. Any other access is left alone. The pass gives callbacks the generic
// address of a generic or global access, and calls them for no other address
// space, so the address alone decides.
static int inFactory(const InputGenGPUFactoryHeader *Factory, void *Pointer) {
  return (uintptr_t)Pointer - (uintptr_t)Factory <
         inputgenGPUGlobalSectionOffset(Factory->NumGPUThreads,
                                        Factory->MaxObjects,
                                        Factory->PoolBytes);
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
// program: GPU thread 0 gives every recorded pointer field of the launch its
// first value, in the form the field was first read in. The program may read
// such a field through a load it marked invariant, which may miss a write made
// earlier in the same launch. The host checked the relations.
// A replay places each object whole, in its first piece, so an offset's
// address is that piece's base plus the offset, up to and including the
// object's end, which a pointer one past it names.
static char *replayAddress(InputGenGPUFactoryHeader *Factory, uint32_t Index,
                           uint64_t Offset) {
  if (!Index)
    return poolOf(Factory) + Offset;
  return poolOf(Factory) + (uint64_t)piecesOf(Factory, Index)->Bases[0] * 16 +
         Offset;
}

void __ig_write_pointer_fields(void *Context) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  if (!findSlot(Factory) || Factory->Mode != INPUTGEN_MODE_REPLAY ||
      threadIndex(Factory) != 0)
    return;
  InputGenGPUFactoryPointerRelation *Relations = tableOf(Factory);
  uint32_t ObjectCount = launchState(Factory)->ObjectCount;
  for (uint32_t I = 0; I + 1 < ObjectCount; ++I)
    writePointer(replayAddress(Factory, Relations[I].OwnerObject,
                               Relations[I].FieldOffset),
                 replayAddress(Factory, Relations[I].TargetObject,
                               Relations[I].TargetOffset),
                 (int32_t)Relations[I].ValueKind);
}

void *__ig_prepare_replay(void *Context, uint64_t ArgumentBytes, void **Slot) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  InputGenGPUResultSlot *Found = findSlot(Factory);
  if (!Found || Factory->Mode != INPUTGEN_MODE_REPLAY)
    return 0;
  *Slot = Found;
  return prepareSlot(Factory, Found, ArgumentBytes);
}

// The program ran unchecked since __ig_prepare_replay and may have overwritten
// the factory header, so use nothing but the slot found before it ran.
void __ig_store_replay_result(void *Slot, uint64_t Low, uint64_t High,
                              uint32_t Kind) {
  InputGenGPUResultSlot *Result = (InputGenGPUResultSlot *)Slot;
  Result->ResultBits[0] = Low;
  Result->ResultBits[1] = High;
  Result->ResultKind = Kind;
}

// A checked access to a live object's data: the object, its key and offset,
// and where the accessed bytes and their mask and input bytes are.
typedef struct ObjectAccess {
  uint32_t Object;
  uint32_t Key;
  uint32_t Offset;
  char *Data;
  unsigned char *Mask;
  char *Input;
  // For a by-value object, the accessed bytes in the thread's slot and the
  // marks of those it holds; null for any other object.
  char *Slot;
  unsigned char *Present;
} ObjectAccess;

void __ig_set_byval_slots(const void *Table, uint32_t Count) {
  __atomic_store_n(&ByValSlotsBits, (uint64_t)(uintptr_t)Table,
                   __ATOMIC_RELAXED);
  __atomic_store_n(&ByValSlotCount, Count, __ATOMIC_RELAXED);
}

// The slot of the by-value object Relation made, or null when the image has
// none for it or the host reserved too little.
static const InputGenGPUByValSlot *
byValSlotFor(const InputGenGPUFactoryHeader *Factory,
             const InputGenGPUFactoryPointerRelation *Relation) {
  const InputGenGPUByValSlot *Slots =
      (const InputGenGPUByValSlot *)(uintptr_t)__atomic_load_n(
          &ByValSlotsBits, __ATOMIC_RELAXED);
  uint32_t Count = __atomic_load_n(&ByValSlotCount, __ATOMIC_RELAXED);
  uint64_t Bytes = launchState((InputGenGPUFactoryHeader *)Factory)
                       ->ByValSlotBytes;
  for (uint32_t I = 0; I < Count; ++I)
    if (Relation->OwnerObject == 0 &&
        Slots[I].ArgumentOffset == Relation->FieldOffset)
      return Slots[I].SlotOffset <= Bytes &&
                     Slots[I].Size <= Bytes - Slots[I].SlotOffset
                 ? &Slots[I]
                 : 0;
  return 0;
}

// Whether object Index is one the program has been given a pointer to in this
// run: object zero, and an object a relation's first touch has supplied.
static int isLive(InputGenGPUFactoryHeader *Factory, uint64_t Index) {
  return Index == 0 ||
         (Index < __scoped_atomic_load_n(&launchState(Factory)->ObjectCount,
                                         __ATOMIC_ACQUIRE,
                                         __MEMORY_SCOPE_DEVICE) &&
          __scoped_atomic_load_n(&tableOf(Factory)[Index - 1].Live,
                                 __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE));
}

// Where the accessed bytes of a by-value object are in the thread's slot.
// Out of line: the thread's index takes many registers, which inlined into
// every callback would raise the generate kernel's count for every program,
// with by-value arguments or not, and so lower the largest team that fits.
static __attribute__((noinline)) void
byValSlotAccess(InputGenGPUFactoryHeader *Factory,
                const InputGenGPUByValSlot *ByVal, int64_t Offset,
                ObjectAccess *Access) {
  InputGenGPULaunchState *Launch = launchState(Factory);
  char *Slots = (char *)Factory + Launch->ByValSlotOffset +
                2 * threadIndex(Factory) * Launch->ByValSlotBytes;
  Access->Slot = Slots + ByVal->SlotOffset + Offset;
  Access->Present = (unsigned char *)Access->Slot + Launch->ByValSlotBytes;
}

// The largest object of the launch: a token's offset reaches it, and the
// largest pool holds it, a multiple of 16.
static uint64_t largestObject(const InputGenGPUFactoryHeader *Factory) {
  uint64_t Largest = Factory->MaxPoolBytes < INPUTGEN_GPU_MAX_OBJECT_BYTES
                         ? Factory->MaxPoolBytes
                         : INPUTGEN_GPU_MAX_OBJECT_BYTES;
  return Largest & ~(uint64_t)15;
}

// Record that an object had to hold End bytes past its pieces; under the lock.
static void needBytes(InputGenGPUFactoryHeader *Factory, uint64_t End) {
  InputGenGPULaunchState *Launch = launchState(Factory);
  uint64_t Need = inputgenGPUAlign16(End);
  if (Need > Launch->NeededObjectBytes)
    Launch->NeededObjectBytes = Need;
}

// An access across pieces apart in the pool, ending at End; under the lock.
// In a generation, when an object of up to the largest size would hold it,
// error 9, recording End so that the host can run again with objects whose
// first piece holds it; error 3 otherwise. Out of line: inlined into every
// callback, it added about 30 KB to each image.
static __attribute__((noinline)) void
needObjectBytes(InputGenGPUFactoryHeader *Factory, uint64_t End) {
  if (Factory->Mode != INPUTGEN_MODE_GENERATE || End > largestObject(Factory)) {
    fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
    return;
  }
  needBytes(Factory, End);
  fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_OBJECT, 0);
}

// Make object Index > 0 of a generation hold End bytes; under the lock. Each
// new piece doubles what the object holds and comes from PoolTop, so it never
// moves, and lies right after the last piece when nothing took the pool since.
// A piece the pool or the largest object cannot hold whole is clipped to the
// most it can, when that holds End, and is the object's last: growth past it is
// error 8. Every request raises NeededObjectBytes, successful or not. Each
// base is stored, then the object's End with release, so that a reader that
// loads End with acquire finds every piece below it. Returns whether the object
// holds End, after reporting error 3 (past the largest object, or a replay,
// whose objects have the capacity the recording gave them) or error 8. Out of
// line, as it runs only when an object grows.
static __attribute__((noinline)) int grow(InputGenGPUFactoryHeader *Factory,
                                          uint32_t Index, uint64_t End) {
  uint64_t Largest = largestObject(Factory);
  if (Factory->Mode != INPUTGEN_MODE_GENERATE || End > Largest) {
    fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
    return 0;
  }
  needBytes(Factory, End);
  InputGenGPULaunchState *Launch = launchState(Factory);
  InputGenGPUObjectPieces *Row = piecesOf(Factory, Index);
  uint64_t First = (uint64_t)Row->First * 16, Have = (uint64_t)Row->End * 16;
  uint64_t Need = inputgenGPUAlign16(End);
  while (Have < Need) {
    // A whole object holds First times a power of two; any other end is a
    // clipped last piece.
    uint64_t Doublings = Have / First;
    if (Have % First || (Doublings & (Doublings - 1))) {
      failPool(Factory, INPUTGEN_GPU_POOL_GROWTH);
      return 0;
    }
    uint32_t Piece = 64u - (uint32_t)__builtin_clzll(Doublings);
    uint64_t Top = Launch->PoolTop, Bytes = Have;
    if (Bytes > Largest - Have)
      Bytes = Largest - Have;
    if (Bytes > Factory->PoolBytes - Top)
      Bytes = Factory->PoolBytes - Top;
    // A clipped piece is the last, so it must hold the end.
    if (Bytes < Have && Have + Bytes < Need) {
      failPool(Factory, INPUTGEN_GPU_POOL_GROWTH);
      return 0;
    }
    __scoped_atomic_store_n(&Row->Bases[Piece], (uint32_t)(Top / 16),
                            __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    Launch->PoolTop = Top + Bytes;
    Have += Bytes;
    __scoped_atomic_store_n(&Row->End, (uint32_t)(Have / 16), __ATOMIC_RELEASE,
                            __MEMORY_SCOPE_DEVICE);
  }
  return 1;
}

// What `locate` returns when the access is past the object's capacity, in
// which case the object to grow and the end it needs are in Access->Object and
// *End; and when its bytes lie in pieces apart in the pool, which no one
// address reaches.
#define INPUTGEN_GPU_LOCATE_GROW 0xffffffffu
#define INPUTGEN_GPU_LOCATE_SPLIT 0xfffffffeu

// Locate the bytes an access of Size bytes uses: the token must name a live
// object (error 6 otherwise), at an offset that is not negative and is a
// multiple of Alignment (error 3 otherwise): the object's base is 16-byte
// aligned, so alignment is the offset's. An access past a by-value object's
// struct is error 3; its object must hold the whole struct, which the program's
// own copy reads in native replay, so an object smaller than the struct is
// treated as an access up to the struct's end. An access past the object's
// capacity is INPUTGEN_GPU_LOCATE_GROW, with the end it needs in *End, which
// growing the object decides (grow); it is error 3 for object 0, the
// arguments. One whose bytes are in pieces apart in the pool is
// INPUTGEN_GPU_LOCATE_SPLIT, with its end in *End. Reports nothing and writes nothing
// shared, so it can run with or without the lock. An object's pieces never
// move: the address Access gives stays valid for the access that uses it. Returns 0, or
// the error or INPUTGEN_GPU_LOCATE_GROW.
static uint32_t locate(InputGenGPUFactoryHeader *Factory, void *Pointer,
                       uint64_t Size, uint64_t Alignment,
                       ObjectAccess *Access, uint64_t *End) {
  uint64_t Id;
  int64_t Offset;
  if (!inputgenGPUDecodePointer((uint64_t)(uintptr_t)Pointer, &Id, &Offset) ||
      !isLive(Factory, Id))
    return INPUTGEN_GPU_FACTORY_ERROR_POINTER;
  uint32_t Index = (uint32_t)Id;
  // The object's first piece, published with its row before the Live that
  // isLive loaded with acquire.
  const InputGenGPUObjectPieces *Row = Index ? piecesOf(Factory, Index) : 0;
  uint64_t First = Row ? (uint64_t)Row->First * 16 : 0;
  // A by-value object holds its struct: an access past it is error 3, which
  // larger objects would not fix.
  const InputGenGPUByValSlot *ByVal = 0;
  if (Index && tableOf(Factory)[Index - 1].ValueKind ==
                   INPUTGEN_GPU_VALUE_BYVAL_POINTER) {
    ByVal = byValSlotFor(Factory, &tableOf(Factory)[Index - 1]);
    if (!ByVal)
      return INPUTGEN_GPU_FACTORY_ERROR_LAYOUT;
  }
  if (Offset < 0 || (Alignment && (uint64_t)Offset % Alignment))
    return INPUTGEN_GPU_FACTORY_ERROR_ACCESS;
  if (ByVal && ((uint64_t)Offset > ByVal->Size ||
                Size > ByVal->Size - (uint64_t)Offset))
    return INPUTGEN_GPU_FACTORY_ERROR_ACCESS;
  // A size near 2^64, as a memset may have, wraps: no object holds it.
  *End = (uint64_t)Offset + Size;
  uint64_t Need = ByVal && ByVal->Size > *End ? ByVal->Size : *End;
  // Within the first piece, which an object always holds whole, the object's
  // end need not be read.
  uint64_t Capacity =
      !Index ? __scoped_atomic_load_n(&launchState(Factory)->ArgumentBytes,
                                      __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE)
      : Need <= First && *End >= Size ? First
                                      : objectEnd(Factory, Index);
  if (ByVal && ByVal->Size > Capacity)
    *End = ByVal->Size;
  Access->Object = Index;
  if (*End > Capacity || *End < Size) {
    if (!Index || !Size || *End < Size)
      return INPUTGEN_GPU_FACTORY_ERROR_ACCESS;
    return INPUTGEN_GPU_LOCATE_GROW;
  }
  // One piece lookup gives both the access's address and whether its bytes
  // are one run of the pool.
  char *Data = poolOf(Factory) + Offset;
  if (Index) {
    uint64_t Start;
    uint32_t Piece = inputgenGPUPieceOf(First, (uint64_t)Offset, &Start);
    if (Size && (uint64_t)Offset - Start + Size > pieceBytes(First, Piece) &&
        !piecesAdjacent(Factory, Index, (uint64_t)Offset,
                        (uint64_t)Offset + Size - 1))
      return INPUTGEN_GPU_LOCATE_SPLIT;
    Data = poolOf(Factory) +
           (uint64_t)__scoped_atomic_load_n(&Row->Bases[Piece],
                                            __ATOMIC_RELAXED,
                                            __MEMORY_SCOPE_DEVICE) *
               16 +
           ((uint64_t)Offset - Start);
  }
  Access->Object = Index;
  Access->Key = Index ? tableOf(Factory)[Index - 1].Key : 0;
  Access->Offset = (uint32_t)Offset;
  Access->Data = Data;
  Access->Mask = (unsigned char *)Data + Factory->PoolBytes;
  Access->Input = Data + 2 * Factory->PoolBytes;
  Access->Slot = 0;
  Access->Present = 0;
  if (ByVal)
    byValSlotAccess(Factory, ByVal, Offset, Access);
  return 0;
}

// Locate an access under the lock, growing its object first when the access
// is past it, and record the error it has: one whose bytes are in pieces apart
// in the pool is error 9, unless Spans, a fill, which writes each piece's
// bytes itself. Known, when not null, is what tryUnlocked located for it, which
// stays valid. Returns whether Access describes bytes; with Spans, they may be
// the first piece's only.
static int resolve(InputGenGPUFactoryHeader *Factory, void *Pointer,
                   uint64_t Size, uint64_t Alignment, ObjectAccess *Access,
                   int Spans, const ObjectAccess *Known) {
  if (Known) {
    *Access = *Known;
    return 1;
  }
  uint64_t End;
  uint32_t Status;
  // Once grown, the object holds the access: one more pass locates it.
  while ((Status = locate(Factory, Pointer, Size, Alignment, Access, &End)) ==
         INPUTGEN_GPU_LOCATE_GROW)
    if (!grow(Factory, Access->Object, End))
      return 0;
  if (Status == INPUTGEN_GPU_LOCATE_SPLIT && Spans) {
    uint64_t Id;
    int64_t Offset;
    inputgenGPUDecodePointer((uint64_t)(uintptr_t)Pointer, &Id, &Offset);
    Access->Data = objectAddress(Factory, Access->Object, (uint64_t)Offset);
    Access->Mask = (unsigned char *)Access->Data + Factory->PoolBytes;
    Access->Input = Access->Data + 2 * Factory->PoolBytes;
    Access->Offset = (uint32_t)Offset;
    Access->Key = tableOf(Factory)[Access->Object - 1].Key;
    Access->Slot = 0;
    Access->Present = 0;
    return 1;
  }
  if (Status == INPUTGEN_GPU_LOCATE_SPLIT)
    needObjectBytes(Factory, End);
  else if (Status)
    fail(Factory, Status, 0);
  return !Status;
}

// The relation of the pointer field being accessed; under the lock.
// Generation creates it on the field's first touch, a load of a pointer of
// kind ValueKind, taking the next object id and its first piece, from PoolTop;
// replay requires it. Returns null after recording an error: error 2 when the
// launch has no object id left, 8 when the pool has no room for the object.
static InputGenGPUFactoryPointerRelation *
relationFor(InputGenGPUFactoryHeader *Factory, const ObjectAccess *Access,
            int32_t ValueKind) {
  InputGenGPUFactoryPointerRelation *Relations = tableOf(Factory);
  InputGenGPULaunchState *Launch = launchState(Factory);
  uint32_t Count = Launch->ObjectCount;
  for (uint32_t I = 0; I + 1 < Count; ++I)
    if (Relations[I].OwnerObject == Access->Object &&
        Relations[I].FieldOffset == Access->Offset)
      return &Relations[I];
  if (Factory->Mode != INPUTGEN_MODE_GENERATE)
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_REPLAY, 0);
  if (Count >= Factory->MaxObjects)
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_CAPACITY, 0);
  uint64_t First = Factory->ObjectBytes, Top = Launch->PoolTop;
  if (ValueKind == INPUTGEN_GPU_VALUE_BYVAL_POINTER) {
    // Its object holds the whole struct, even when the program reads none of
    // it, as the program's own copy reads all of it in native replay: its
    // first piece is the struct, when that is larger than a first piece, and
    // it never grows, as an access past the struct is error 3.
    InputGenGPUFactoryPointerRelation Wanted = {0};
    Wanted.OwnerObject = Access->Object;
    Wanted.FieldOffset = Access->Offset;
    const InputGenGPUByValSlot *ByVal = byValSlotFor(Factory, &Wanted);
    if (!ByVal)
      return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_LAYOUT, 0);
    if (ByVal->Size > largestObject(Factory))
      return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
    if (inputgenGPUAlign16(ByVal->Size) > First)
      First = inputgenGPUAlign16(ByVal->Size);
  }
  if (Top > Factory->PoolBytes || First > Factory->PoolBytes - Top) {
    failPool(Factory, INPUTGEN_GPU_POOL_CREATION);
    return 0;
  }
  // Its first piece, published with the row by ObjectCount's release below,
  // and by the Live that the field's load sets after it.
  InputGenGPUObjectPieces *Pieces = piecesOf(Factory, Count);
  Pieces->First = Pieces->End = (uint32_t)(First / 16);
  Pieces->Bases[0] = (uint32_t)(Top / 16);
  Launch->PoolTop = Top + First;
  InputGenGPUFactoryPointerRelation *Relation = &Relations[Count - 1];
  Relation->OwnerObject = Access->Object;
  Relation->FieldOffset = Access->Offset;
  Relation->TargetObject = Count;
  Relation->TargetOffset = 0;
  Relation->ValueKind = (uint32_t)ValueKind;
  // The row's Live is zero: rows past ObjectCount are zero, and Live is only
  // ever set, atomically, by the first load of a field that points here.
  Relation->Key = inputgenGPUObjectKey(Access->Key, Access->Offset);
  __scoped_atomic_store_n(&Launch->ObjectCount, Count + 1, __ATOMIC_RELEASE,
                          __MEMORY_SCOPE_DEVICE);
  return Relation;
}

// A store or a memset touching unseen bytes first: in a generation they are
// written first, with 0 as their initial value in the data and the saved
// input, so that a thread reading them before the program's own store reads a
// value both replays start with; in a replay they are not input. A pointer
// store supplies the bytes itself.
static unsigned char writtenState(const InputGenGPUFactoryHeader *Factory,
                                  int Pointer) {
  return Factory->Mode == INPUTGEN_MODE_GENERATE && !Pointer
             ? INPUTGEN_GPU_BYTE_WRITTEN
             : INPUTGEN_GPU_BYTE_NOT_INPUT;
}

// The initial 0 of the bytes the thread claimed among Size at Access.
static void zeroClaimed(const ObjectAccess *Access, uint64_t Size) {
  MarkReader Reader = markReader();
  for (uint64_t I = 0; I < Size; ++I)
    if (readMark(&Reader, &Access->Mask[I]) == INPUTGEN_GPU_BYTE_CLAIMED)
      Access->Data[I] = Access->Input[I] = 0;
}

// Under the lock: claim, write and publish a store's or a fill's unseen bytes,
// in one run of the pool.
static void markWritten(InputGenGPUFactoryHeader *Factory,
                        const ObjectAccess *Access, uint64_t Size,
                        int Pointer) {
  claimRange(Access->Mask, Size, 0);
  zeroClaimed(Access, Size);
  INPUTGEN_TEST_HOOK(0);
  settleRange(Access->Mask, Size, 0, writtenState(Factory, Pointer));
  INPUTGEN_TEST_HOOK(2);
}

// The value of an unseen input, drawn from the seed and the accessed field,
// named by its object's key, so it depends neither on the order of loads nor
// on which thread reached the object first.
static int generatedBits(const InputGenGPUFactoryHeader *Factory,
                         const ObjectAccess *Access, int64_t Size,
                         int32_t ValueKind, int64_t HintMin, int64_t HintMax,
                         const int64_t *Candidates, int32_t CandidateCount,
                         uint64_t Bits[2]) {
  uint64_t Field = (uint64_t)Access->Key << 32 | Access->Offset;
  uint64_t Random = inputgenGPUMix(
      inputgenGPUMix(Factory->Seed + 0x9e3779b97f4a7c15ULL) ^ Field);
  InputGenGPUValueRanges Ranges = {Factory->IntMin, Factory->IntMax,
                                   Factory->FloatMin, Factory->FloatMax};
  return inputgenGPUDrawValue(&Ranges, Random, Access->Offset, Size, ValueKind,
                              HintMin, HintMax, Candidates, CandidateCount,
                              Bits);
}

// The bytes a load whose values the pass bounded is about to read, whoever
// gave them: drawn now, drawn by another access, written by the program or
// recorded. Outside the bound they are a value the program may not hold there,
// such as a C bool of 12, so the load does not run (error 5). The pass gives
// atomic loads no bound, since another thread may store to their bytes
// outside the lock.
static int outOfBounds(const ObjectAccess *Access, int64_t Size,
                       int32_t ValueKind, int64_t HintMin, int64_t HintMax) {
  if (!(ValueKind &
        (INPUTGEN_GPU_VALUE_LEGAL | INPUTGEN_GPU_VALUE_BOOL_BYTES)))
    return 0;
  uint64_t Value = 0;
  for (uint32_t I = 0; I < (uint32_t)Size; ++I) {
    unsigned char Byte = (unsigned char)Access->Data[I];
    if ((ValueKind & INPUTGEN_GPU_VALUE_BOOL_BYTES) && Byte > 1)
      return 1;
    Value |= (uint64_t)Byte << (8 * I);
  }
  if (ValueKind & INPUTGEN_GPU_VALUE_LEGAL) {
    // Sign-extended from the access's width, as the bound is.
    int64_t Signed = Size < 8 ? (int64_t)(Value << (64 - 8 * Size)) >>
                                    (64 - 8 * Size)
                              : (int64_t)Value;
    if (Signed < HintMin || Signed > HintMax)
      return 1;
  }
  return 0;
}

static void *legalRead(InputGenGPUFactoryHeader *Factory,
                       const ObjectAccess *Access, int64_t Size,
                       int32_t ValueKind, int64_t HintMin, int64_t HintMax,
                       void *Pointer) {
  return outOfBounds(Access, Size, ValueKind, HintMin, HintMax)
             ? fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer)
             : Access->Data;
}

// What a memory callback asks for, so that one locked section serves all three:
// a load, a store, or the range of a memset the runtime fills itself
// (REQUEST_FILL, __ig_memset), which may lie in pieces apart in the pool.
enum { REQUEST_LOAD, REQUEST_STORE, REQUEST_FILL };
typedef struct Request {
  int Kind;
  void *Pointer;
  uint64_t Size;
  uint64_t Alignment;
  int32_t ValueKind;
  int64_t HintMin;
  int64_t HintMax;
  const int64_t *Candidates;
  int32_t CandidateCount;
  // What tryUnlocked located, when it located the access: an object's pieces
  // never move and its bytes stay where they are, so the locked path uses it
  // rather than locating the access again under the lock.
  int Located;
  ObjectAccess Access;
  // What an unlocked attempt that served the request gives the program.
  void *Result;
} Request;

static int isPointerKind(int32_t ValueKind) {
  return ValueKind == INPUTGEN_GPU_VALUE_POINTER ||
         ValueKind == INPUTGEN_GPU_VALUE_GLOBAL_POINTER ||
         ValueKind == INPUTGEN_GPU_VALUE_BYVAL_POINTER;
}

// Whether a load of ValueSize bytes of value kind ValueKind is one the runtime
// serves as a scalar input.
static int isScalarKind(int32_t ValueKind, int64_t ValueSize) {
  return ValueKind == INPUTGEN_GPU_VALUE_INTEGER ||
         ValueKind ==
             (INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_ASCENDING) ||
         ValueKind ==
             (INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_EXACT_HINT) ||
         (ValueKind == (INPUTGEN_GPU_VALUE_INTEGER |
                        INPUTGEN_GPU_VALUE_EXACT_HINT |
                        INPUTGEN_GPU_VALUE_LEGAL) &&
          ValueSize <= 8) ||
         (ValueKind ==
              (INPUTGEN_GPU_VALUE_INTEGER | INPUTGEN_GPU_VALUE_BOOL_BYTES) &&
          ValueSize <= 8) ||
         ValueKind == INPUTGEN_GPU_VALUE_FLOAT ||
         ValueKind == INPUTGEN_GPU_VALUE_DOUBLE ||
         (ValueKind == INPUTGEN_GPU_VALUE_HALF && ValueSize == 2) ||
         (ValueKind == INPUTGEN_GPU_VALUE_INTEGER128 && ValueSize == 16);
}

// A load of an object's bytes, which draws those still unseen in a generation
// and gives their address. With Skip, the bytes it marks are a thread's own
// (in a by-value object's slot), so they are neither drawn nor checked, and the
// caller checks what the thread reads.
static void *loadObject(InputGenGPUFactoryHeader *Factory, const Request *R,
                        const ObjectAccess *Object,
                        const unsigned char *Skip) {
  void *Pointer = R->Pointer;
  int64_t ValueSize = (int64_t)R->Size;
  int32_t ValueKind = R->ValueKind;
  ObjectAccess Access = *Object;

  if (isPointerKind(ValueKind)) {
    // Pointer fields record object relationships, never a serialized address.
    if (ValueSize != (int64_t)sizeof(void *))
      return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
    // As for scalars, the first touch decides. A field the program or an
    // earlier load already wrote holds its pointer, so the load reads it. Only
    // an unseen field takes its initial value from a relation. Any byte read as
    // a scalar input, or a field only partly written, has no pointer value.
    // The whole field is claimed first, so that the relation is made only for
    // a field no other access decided any of.
    claimRange(Access.Mask, (uint64_t)ValueSize, 0);
    INPUTGEN_TEST_HOOK(5);
    uint32_t Claimed = 0, Supplied = 0;
    MarkReader Reader = markReader();
    for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I) {
      unsigned char Mark = readMark(&Reader, &Access.Mask[I]);
      Claimed += Mark == INPUTGEN_GPU_BYTE_CLAIMED;
      Supplied += Mark == INPUTGEN_GPU_BYTE_NOT_INPUT ||
                  Mark == INPUTGEN_GPU_BYTE_WRITTEN;
    }
    if (Supplied == (uint32_t)ValueSize)
      return Access.Data;
    InputGenGPUFactoryPointerRelation *Relation = 0;
    if (Claimed != (uint32_t)ValueSize)
      fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, 0);
    else
      Relation = relationFor(Factory, &Access, ValueKind);
    if (!Relation) {
      // Reported first, then given back.
      settleRange(Access.Mask, (uint64_t)ValueSize, 0,
                  INPUTGEN_GPU_BYTE_UNSEEN);
      return Pointer;
    }
    // The field's first value is the target's token, the same for both pointer
    // kinds, and the target is live from now on. The field may be anywhere,
    // such as in a packed struct, so its bytes are copied.
    uint64_t Token = inputgenGPUEncodePointer(Relation->TargetObject,
                                              (int64_t)Relation->TargetOffset);
    __builtin_memcpy(Access.Data, &Token, sizeof(Token));
    INPUTGEN_TEST_HOOK(0);
    // Object zero, a target a record may name, is always live.
    if (Relation->TargetObject)
      publishLive(&tableOf(Factory)[Relation->TargetObject - 1]);
    INPUTGEN_TEST_HOOK(1);
    settleRange(Access.Mask, (uint64_t)ValueSize, 0,
                INPUTGEN_GPU_BYTE_NOT_INPUT);
    INPUTGEN_TEST_HOOK(2);
    return Access.Data;
  }

  if (!isScalarKind(ValueKind, ValueSize))
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
  // The pass gives no scalar wider than 16 bytes (i128), as the drawn bits
  // hold.
  if (ValueSize > 16)
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
  // Only unseen bytes take a generated value, so generate only when there is
  // one, and never on replay, whose input is all in the record. The access's
  // unseen bytes, apart from those Skip marks, are claimed first; their marks
  // are then the thread's to change.
  claimRange(Access.Mask, (uint64_t)ValueSize, Skip);
  INPUTGEN_TEST_HOOK(5);
  unsigned char Marks[16];
  MarkReader Reader = markReader();
  for (uint32_t I = 0; I < (uint32_t)ValueSize; ++I)
    Marks[I] = readMark(&Reader, &Access.Mask[I]);
  uint32_t First = 0;
  while (First < (uint32_t)ValueSize &&
         (Marks[First] != INPUTGEN_GPU_BYTE_CLAIMED || (Skip && Skip[First])))
    ++First;
  if (First == (uint32_t)ValueSize)
    return Skip ? Access.Data
                : legalRead(Factory, &Access, ValueSize, ValueKind,
                            R->HintMin, R->HintMax, Pointer);
  uint64_t Bits[2] = {0, 0};
  // In a replay the input is all in the record; or no value of the range fits
  // this access. Reported first, then the bytes are given back.
  if (Factory->Mode == INPUTGEN_MODE_REPLAY ||
      !generatedBits(Factory, &Access, ValueSize, ValueKind, R->HintMin,
                     R->HintMax, R->Candidates, R->CandidateCount, Bits)) {
    fail(Factory,
         Factory->Mode == INPUTGEN_MODE_REPLAY ? INPUTGEN_GPU_FACTORY_ERROR_REPLAY
                                               : INPUTGEN_GPU_FACTORY_ERROR_TYPE,
         0);
    settleRange(Access.Mask, (uint64_t)ValueSize, Skip,
                INPUTGEN_GPU_BYTE_UNSEEN);
    return Pointer;
  }
  // Data and saved input first, then the marks, so that no byte is seen
  // decided before its value is in place.
  for (uint32_t I = First; I < (uint32_t)ValueSize; ++I)
    if (Marks[I] == INPUTGEN_GPU_BYTE_CLAIMED && !(Skip && Skip[I]))
      Access.Data[I] = Access.Input[I] = (char)(Bits[I / 8] >> (I % 8 * 8));
  INPUTGEN_TEST_HOOK(0);
  // A load the pass bounded is checked while its new bytes are still claimed,
  // and an error reported before they are published: no store can then pass
  // its error check on a byte decided after the drawn ones. A by-value load
  // checks its slot afterwards instead (loadByVal).
  int Rejected = !Skip && outOfBounds(&Access, ValueSize, ValueKind,
                                      R->HintMin, R->HintMax);
  if (Rejected)
    fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, 0);
  settleRange(Access.Mask, (uint64_t)ValueSize, Skip, INPUTGEN_GPU_BYTE_INPUT);
  INPUTGEN_TEST_HOOK(2);
  return Rejected ? Pointer : Access.Data;
}

// How many of the Size bytes of an access the thread's slot holds.
static uint32_t heldBytes(const ObjectAccess *Access, uint32_t Size) {
  uint32_t Held = 0;
  for (uint32_t I = 0; I < Size; ++I)
    Held += Access->Present[I] != 0;
  return Held;
}

// Copy the bytes the thread's slot lacks from the shared object, which has
// decided them, and mark them held.
static void copyMissing(const ObjectAccess *Access, uint32_t Size) {
  for (uint32_t I = 0; I < Size; ++I)
    if (!Access->Present[I]) {
      Access->Slot[I] = Access->Data[I];
      Access->Present[I] = 1;
    }
}

// The value a load reads from the thread's slot, which holds all its bytes.
static void *readSlot(InputGenGPUFactoryHeader *Factory, const Request *R,
                      const ObjectAccess *Access) {
  ObjectAccess InSlot = *Access;
  InSlot.Data = Access->Slot;
  return legalRead(Factory, &InSlot, (int64_t)R->Size, R->ValueKind, R->HintMin,
                   R->HintMax, R->Pointer);
}

// A load of a by-value object. The bytes the thread's slot lacks are first
// loaded from the shared object, drawn as any object's on the launch's first
// touch, and copied in; the slot holds them from then on, as it holds the
// thread's writes, so the load, and an atomic that writes through the address
// it gives, use the slot. A pointer field takes its first value whole.
static void *loadByVal(InputGenGPUFactoryHeader *Factory, const Request *R,
                       const ObjectAccess *Access) {
  uint32_t Size = (uint32_t)R->Size, Held = heldBytes(Access, Size);
  if (Held != Size) {
    int Pointer = isPointerKind(R->ValueKind);
    if (Pointer && Held)
      return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, R->Pointer);
    void *Shared = loadObject(Factory, R, Access, Pointer ? 0 : Access->Present);
    if (Shared != Access->Data)
      return Shared;
    copyMissing(Access, Size);
  }
  return readSlot(Factory, R, Access);
}

static void *serveLoad(InputGenGPUFactoryHeader *Factory, const Request *R) {
  ObjectAccess Access;
  if (!resolve(Factory, R->Pointer, R->Size, R->Alignment, &Access, 0,
               R->Located ? &R->Access : 0))
    return R->Pointer;
  return Access.Slot ? loadByVal(Factory, R, &Access)
                     : loadObject(Factory, R, &Access, 0);
}

// The bytes of the piece of object Index > 0 that holds Offset, from Offset
// on, at most Size of them.
static uint64_t pieceLeft(InputGenGPUFactoryHeader *Factory, uint32_t Index,
                          uint64_t Offset, uint64_t Size) {
  uint64_t First = (uint64_t)piecesOf(Factory, Index)->First * 16, Start;
  uint32_t Piece = inputgenGPUPieceOf(First, Offset, &Start);
  uint64_t Left = pieceBytes(First, Piece) - (Offset - Start);
  return Size < Left ? Size : Left;
}

// The part of a fill's range in the piece holding Offset: at most Size bytes.
static ObjectAccess spanAt(InputGenGPUFactoryHeader *Factory,
                           const ObjectAccess *Access, uint64_t Offset,
                           uint64_t Size, uint64_t *Bytes) {
  *Bytes = pieceLeft(Factory, Access->Object, Offset, Size);
  ObjectAccess Span = *Access;
  Span.Data = objectAddress(Factory, Access->Object, Offset);
  Span.Mask = (unsigned char *)Span.Data + Factory->PoolBytes;
  Span.Input = Span.Data + 2 * Factory->PoolBytes;
  return Span;
}

// A fill's Size bytes from Access's offset, which may lie in pieces apart in
// the pool, decided at once as markWritten decides one run: every piece's
// unseen bytes claimed first, then written, then published. Out of line, as
// only a fill's first touch comes here.
static __attribute__((noinline)) void
markWrittenSpans(InputGenGPUFactoryHeader *Factory, const ObjectAccess *Access,
                 uint64_t Size) {
  if (!Access->Object ||
      isContiguous(Factory, Access->Object, Access->Offset, Size)) {
    markWritten(Factory, Access, Size, 0);
    return;
  }
  uint64_t Bytes;
  for (uint64_t Offset = Access->Offset, Left = Size; Left;
       Offset += Bytes, Left -= Bytes) {
    ObjectAccess Span = spanAt(Factory, Access, Offset, Left, &Bytes);
    claimRange(Span.Mask, Bytes, 0);
  }
  for (uint64_t Offset = Access->Offset, Left = Size; Left;
       Offset += Bytes, Left -= Bytes) {
    ObjectAccess Span = spanAt(Factory, Access, Offset, Left, &Bytes);
    zeroClaimed(&Span, Bytes);
  }
  INPUTGEN_TEST_HOOK(0);
  for (uint64_t Offset = Access->Offset, Left = Size; Left;
       Offset += Bytes, Left -= Bytes) {
    ObjectAccess Span = spanAt(Factory, Access, Offset, Left, &Bytes);
    settleRange(Span.Mask, Bytes, 0, writtenState(Factory, 0));
    INPUTGEN_TEST_HOOK(6);
  }
  INPUTGEN_TEST_HOOK(2);
}

static void *serve(InputGenGPUFactoryHeader *Factory, const Request *R) {
  if (R->Kind == REQUEST_LOAD)
    return serveLoad(Factory, R);
  int Fill = R->Kind == REQUEST_FILL;
  ObjectAccess Access;
  if (!resolve(Factory, R->Pointer, R->Size, R->Alignment, &Access, Fill,
               R->Located ? &R->Access : 0))
    return Fill ? 0 : R->Pointer;
  // A thread's write to a by-value object is its own.
  if (Access.Slot) {
    for (uint64_t I = 0; I < R->Size; ++I)
      Access.Present[I] = 1;
    return Access.Slot;
  }
  if (Fill) {
    markWrittenSpans(Factory, &Access, R->Size);
    return Access.Data;
  }
  markWritten(Factory, &Access, R->Size,
              R->Kind == REQUEST_STORE &&
                  (R->ValueKind == INPUTGEN_GPU_VALUE_POINTER ||
                   R->ValueKind == INPUTGEN_GPU_VALUE_GLOBAL_POINTER));
  return Access.Data;
}

// What the marks of a pointer-kind load's bytes say of the field: every byte
// supplied (it holds a pointer), an unseen byte (the lock decides), or all
// decided and some scalar input (not a pointer: error 5). Each mark is loaded
// with acquire.
enum { FIELD_POINTER, FIELD_UNSEEN, FIELD_NOT_POINTER, FIELD_CLAIMED };
static int pointerField(const ObjectAccess *Access, uint32_t Size) {
  uint32_t Unseen = 0, Supplied = 0, Claimed = 0;
  MarkReader Reader = markReader();
  for (uint32_t I = 0; I < Size; ++I) {
    unsigned char Mark = readMark(&Reader, &Access->Mask[I]);
    Unseen += Mark == INPUTGEN_GPU_BYTE_UNSEEN;
    Claimed += Mark == INPUTGEN_GPU_BYTE_CLAIMED;
    Supplied += Mark == INPUTGEN_GPU_BYTE_NOT_INPUT ||
                Mark == INPUTGEN_GPU_BYTE_WRITTEN;
  }
  return Claimed          ? FIELD_CLAIMED
         : Supplied == Size ? FIELD_POINTER
         : Unseen           ? FIELD_UNSEEN
                            : FIELD_NOT_POINTER;
}

// What an unlocked attempt did: served the request (its result in R), found
// a byte another thread is deciding (try again), or needs the lock.
enum { ATTEMPT_DONE, ATTEMPT_RETRY, ATTEMPT_LOCK };

static int done(Request *R, void *Result) {
  R->Result = Result;
  return ATTEMPT_DONE;
}

// The unlocked first touch of a load or store in a generation whose marks lie
// in one word, read as Value: one claim of its unseen bytes, then their data
// and saved input, then their marks, with no wait and no other word, so that
// the claim always ends within the attempt. A failed claim owns nothing. Out of
// line, as only a first touch reaches it, and so that its shape is one a test
// can check on every target (lock-shape.c).
static __attribute__((noinline)) int claimOneWord(InputGenGPUFactoryHeader *Factory, Request *R,
                        const ObjectAccess *Access, uint64_t Value) {
  uint32_t Size = (uint32_t)R->Size;
  uintptr_t Begin = (uintptr_t)Access->Mask, Word = Begin & ~(uintptr_t)7;
  uint64_t Unseen = bytesIn(Value, wordBytes(Word, Begin, Begin + Size),
                            INPUTGEN_GPU_BYTE_UNSEEN);
  if (!claimWord(Word, Value, Unseen))
    return ATTEMPT_RETRY;
  INPUTGEN_TEST_HOOK(5);
  int Pointer = R->ValueKind == INPUTGEN_GPU_VALUE_POINTER ||
                R->ValueKind == INPUTGEN_GPU_VALUE_GLOBAL_POINTER;
  unsigned char To = R->Kind == REQUEST_LOAD ? INPUTGEN_GPU_BYTE_INPUT
                                              : writtenState(Factory, Pointer);
  uint64_t Bits[2] = {0, 0};
  if (R->Kind == REQUEST_LOAD &&
      !generatedBits(Factory, Access, (int64_t)Size, R->ValueKind, R->HintMin,
                     R->HintMax, R->Candidates, R->CandidateCount, Bits)) {
    // No value of the range fits: reported first, then given back.
    fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, 0);
    __scoped_atomic_fetch_xor(markWord(Word),
                              marksOf(Unseen, INPUTGEN_GPU_BYTE_CLAIMED),
                              __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    return done(R, R->Pointer);
  }
  for (uint32_t I = 0; I < Size; ++I)
    if (Unseen >> (8 * ((Begin + I) % 8)) & 0xff)
      Access->Data[I] = Access->Input[I] =
          R->Kind == REQUEST_LOAD ? (char)(Bits[I / 8] >> (I % 8 * 8)) : 0;
  INPUTGEN_TEST_HOOK(0);
  // Checked while the drawn bytes are claimed, and reported before they are
  // published, as under the lock (loadObject).
  int Rejected = R->Kind == REQUEST_LOAD &&
                 outOfBounds(Access, (int64_t)Size, R->ValueKind, R->HintMin,
                             R->HintMax);
  if (Rejected)
    fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE, 0);
  __scoped_atomic_fetch_xor(markWord(Word),
                            marksOf(Unseen, INPUTGEN_GPU_BYTE_CLAIMED ^ To),
                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
  INPUTGEN_TEST_HOOK(2);
  return done(R, Rejected ? R->Pointer : Access->Data);
}

// Serve a request without the launch-wide lock when it can be: every byte it
// uses decided, which never changes, after the checks the locked path makes
// for a decided access; or, in a generation, a scalar load's or a store's
// first touch whose marks lie in one word (claimOneWord). A byte another
// thread has claimed is ATTEMPT_RETRY: it is never read as a decided state.
// Anything else, with what it located in R for the locked path, is
// ATTEMPT_LOCK: a first touch across words, of a pointer field or of a
// by-value object's shared bytes, any first touch in a replay, an error to
// report other than the ones below, or a larger object to ask for. It reports,
// lock-free, a decided scalar read as a pointer, a partly held pointer member,
// and a bounded load's value out of its bounds. A byte is read through its
// mark, loaded with acquire, so that its data and saved input are in place; a
// row's Live and ObjectCount are loaded with acquire by `locate`. Out of line:
// inlined into every callback it would raise the generate kernel's registers,
// and so lower the largest team that launches.
static __attribute__((noinline)) int
tryUnlocked(InputGenGPUFactoryHeader *Factory, Request *R) {
  uint64_t End;
  R->Located = 0;
  if (locate(Factory, R->Pointer, R->Size, R->Alignment, &R->Access, &End))
    return ATTEMPT_LOCK;
  R->Located = 1;
  ObjectAccess Access = R->Access;
  uint32_t Size = (uint32_t)R->Size;
  if (Access.Slot) {
    // A thread's write to a by-value object is its own: no lock, no mark.
    if (R->Kind != REQUEST_LOAD) {
      for (uint32_t I = 0; I < Size; ++I)
        Access.Present[I] = 1;
      return done(R, Access.Slot);
    }
    // A load: what the slot holds, and for the bytes it lacks what the shared
    // object has decided, as loadByVal reads them. An unseen byte, or a kind
    // loadObject would reject, takes the lock.
    uint32_t Held = heldBytes(&Access, Size);
    if (Held == Size)
      return done(R, readSlot(Factory, R, &Access));
    if (isPointerKind(R->ValueKind)) {
      if (Held)
        return done(R, fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE,
                            R->Pointer));
      if (R->Size != sizeof(void *))
        return ATTEMPT_LOCK;
      int Field = pointerField(&Access, Size);
      if (Field == FIELD_CLAIMED)
        return ATTEMPT_RETRY;
      if (Field == FIELD_UNSEEN)
        return ATTEMPT_LOCK;
      if (Field == FIELD_NOT_POINTER)
        return done(R, fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_TYPE,
                            R->Pointer));
    } else {
      if (!isScalarKind(R->ValueKind, (int64_t)R->Size))
        return ATTEMPT_LOCK;
      MarkReader Reader = markReader();
      for (uint32_t I = 0; I < Size; ++I) {
        if (Access.Present[I])
          continue;
        unsigned char Mark = readMark(&Reader, &Access.Mask[I]);
        if (Mark == INPUTGEN_GPU_BYTE_CLAIMED)
          return ATTEMPT_RETRY;
        if (Mark == INPUTGEN_GPU_BYTE_UNSEEN)
          return ATTEMPT_LOCK;
      }
    }
    copyMissing(&Access, Size);
    return done(R, readSlot(Factory, R, &Access));
  }
  if (R->Kind == REQUEST_LOAD && isPointerKind(R->ValueKind)) {
    if (R->Size != sizeof(void *))
      return ATTEMPT_LOCK;
    int Field = pointerField(&Access, Size);
    return Field == FIELD_CLAIMED   ? ATTEMPT_RETRY
           : Field == FIELD_UNSEEN  ? ATTEMPT_LOCK
           : Field == FIELD_POINTER ? done(R, Access.Data)
                                    : done(R, fail(Factory,
                                                   INPUTGEN_GPU_FACTORY_ERROR_TYPE,
                                                   R->Pointer));
  }
  if (R->Kind == REQUEST_LOAD && !isScalarKind(R->ValueKind, (int64_t)R->Size))
    return ATTEMPT_LOCK;
  MarkReader Reader = markReader();
  int Unseen = 0;
  for (uint64_t I = 0; I < R->Size; ++I) {
    unsigned char Mark = readMark(&Reader, &Access.Mask[I]);
    if (Mark == INPUTGEN_GPU_BYTE_CLAIMED)
      return ATTEMPT_RETRY;
    Unseen |= Mark == INPUTGEN_GPU_BYTE_UNSEEN;
  }
  if (!Unseen)
    return done(R, R->Kind != REQUEST_LOAD
                       ? Access.Data
                       : legalRead(Factory, &Access, (int64_t)R->Size,
                                   R->ValueKind, R->HintMin, R->HintMax,
                                   R->Pointer));
  // The marks were one word, the one Reader read, when the access's bytes lie
  // in one word.
  if (Factory->Mode != INPUTGEN_MODE_GENERATE || R->Kind == REQUEST_FILL ||
      (uintptr_t)Access.Mask % 8 + R->Size > 8)
    return ATTEMPT_LOCK;
  return claimOneWord(Factory, R, &Access, Reader.Value);
}

// Serve a request for a token under the launch-wide lock. Only the requests
// tryUnlocked sent to the lock come here, from dispatch, so the
// lanes that reach it are the ones with a first touch to make, an error to
// report or a larger object to ask for. The lanes of a warp or wavefront that
// reach it take turns: on hardware that runs a wavefront in lockstep the mask of
// active lanes in the branch is exactly those lanes, the same in each of them,
// so the loop over it is uniform, and inside the if exactly one lane is active,
// which takes the lock, serves and releases before the if ends; where lanes run
// independently, each lane's own mask contains it, so it is served once. So on
// lockstep hardware a lane spins only while a lane of another warp or wavefront
// holds the lock, never one of its own, which could not run to release it;
// where lanes run independently a lane may wait for one of its own warp, which
// can run. The holder waits for nothing while it holds the lock: serve never
// takes it again, and fail is one compare-and-swap.
// Take the launch-wide lock. A thread that finds it held reads it until it is
// free before trying again, rather than exchanging it each time: the
// exchanges of many waiting threads would queue the holder's own accesses
// behind them.
static void takeLock(INPUTGEN_GPU_GLOBAL uint32_t *Lock) {
  while (__scoped_atomic_exchange_n(Lock, 1u, __ATOMIC_ACQUIRE,
                                    __MEMORY_SCOPE_DEVICE))
    do
      INPUTGEN_TEST_HOOK(3);
    while (__scoped_atomic_load_n(Lock, __ATOMIC_RELAXED,
                                  __MEMORY_SCOPE_DEVICE));
}

// Out of line, as NVPTX already kept it: with its backend's costs AMDGPU
// inlined it into each of the three callbacks, which put the slow path's
// registers on every access.
static __attribute__((noinline)) void *locked(InputGenGPUFactoryHeader *Factory,
                                              Request *R) {
  INPUTGEN_GPU_GLOBAL uint32_t *Lock =
      (INPUTGEN_GPU_GLOBAL uint32_t *)&launchState(Factory)->Lock;
  void *Result = R->Pointer;
  for (uint64_t Left = activeLanes(); Left; Left &= Left - 1)
    if (laneId() == (uint32_t)__builtin_ctzll(Left)) {
      // What made the lane need the lock may be decided by now, by a lane
      // that took its turn before it or by another warp, as when many
      // threads first touch one pointer field at once: one more unlocked
      // attempt, which waits for nothing, serves it without the lock.
      if (tryUnlocked(Factory, R) == ATTEMPT_DONE) {
        Result = R->Result;
      } else {
        takeLock(Lock);
        Result = serve(Factory, R);
        __scoped_atomic_store_n(Lock, 0u, __ATOMIC_RELEASE,
                                __MEMORY_SCOPE_DEVICE);
      }
    }
  return Result;
}

// Serve a memory callback's request: unlocked attempts while a byte it needs
// is being decided by another thread, then the lock if it needs it. Every
// attempt runs to its end without waiting, and the loop's only way back is
// after one, so on hardware that runs a warp or wavefront in lockstep a lane
// that tries again never waits for one of its own that is masked off in the
// middle of an attempt. The lanes that entered then rejoin (rejoinLanes), so
// that the program's own accesses after the callback run as its own code
// would run them.
static void *dispatch(InputGenGPUFactoryHeader *Factory, Request *R) {
  uint64_t Entered = activeLanes();
  int Attempt;
  while ((Attempt = tryUnlocked(Factory, R)) == ATTEMPT_RETRY)
    INPUTGEN_TEST_HOOK(3);
  void *Result = Attempt == ATTEMPT_DONE ? R->Result : locked(Factory, R);
  rejoinLanes(Entered);
  return Result;
}

// A pointer without the token tag is a real address: outside the factory it is
// left alone, and inside it is error 6, as the program is only ever given
// tokens of factory objects.
static void *untagged(InputGenGPUFactoryHeader *Factory, void *Pointer) {
  if (inFactory(Factory, Pointer))
    return fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_POINTER, Pointer);
  return Pointer;
}

void *__ig_pre_load(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                    int64_t Alignment, int32_t ValueKind, int64_t HintMin,
                    int64_t HintMax, const int64_t *Candidates,
                    int32_t CandidateCount) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  (void)PointerAS;
  if (!inputgenGPUHasPointerTag((uint64_t)(uintptr_t)Pointer))
    return untagged(Factory, Pointer);
  Request R = {REQUEST_LOAD, Pointer,  (uint64_t)ValueSize,
               (uint64_t)Alignment, ValueKind, HintMin,
               HintMax,      Candidates, CandidateCount};
  return dispatch(Factory, &R);
}

void *__ig_pre_store(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                     int64_t Alignment, int32_t ValueKind) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  (void)PointerAS;
  if (!inputgenGPUHasPointerTag((uint64_t)(uintptr_t)Pointer))
    return untagged(Factory, Pointer);
  Request R = {REQUEST_STORE, Pointer, (uint64_t)ValueSize,
               (uint64_t)Alignment, ValueKind, 0, 0, 0, 0};
  return dispatch(Factory, &R);
}

// Size bytes of Value at To, one by one when the program's memset was
// volatile.
static void fill(char *To, int32_t Value, uint64_t Size, int32_t Volatile) {
  if (Volatile) {
    volatile char *Bytes = To;
    for (uint64_t I = 0; I < Size; ++I)
      Bytes[I] = (char)Value;
    return;
  }
  __builtin_memset(To, Value, Size);
}

// The generate image's memset: the runtime writes the range, which may lie in
// pieces apart in the pool, after checking all of it and marking its unseen
// bytes written, growing its object first, so that a range that fails
// anywhere writes nothing. A token's range must lie in one live object, at an
// offset that is a multiple of Alignment (error 3 otherwise; error 6 for an
// object not reached yet). A by-value object's range is the thread's own slot.
// A real address is written whole when the range lies outside the factory;
// one inside it is error 6, and one that reaches the factory or wraps around
// the address space error 3. Nothing is written when an error is pending,
// which the check the pass puts after the call then stops at.
void __ig_memset(void *Pointer, int32_t PointerAS, int32_t Value, uint64_t Size,
                 uint64_t Alignment, int32_t Volatile) {
  InputGenGPUFactoryHeader *Factory = currentFactory();
  (void)PointerAS;
  if (Size == 0)
    return;
  if (!inputgenGPUHasPointerTag((uint64_t)(uintptr_t)Pointer)) {
    if (inFactory(Factory, Pointer)) {
      fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_POINTER, 0);
      return;
    }
    // Its distance to the factory is the most it may write.
    if (Size - 1 > UINTPTR_MAX - (uintptr_t)Pointer ||
        Size > (uintptr_t)Factory - (uintptr_t)Pointer) {
      fail(Factory, INPUTGEN_GPU_FACTORY_ERROR_ACCESS, 0);
      return;
    }
    if (!__ig_error_pending())
      fill((char *)Pointer, Value, Size, Volatile);
    return;
  }
  Request R = {REQUEST_FILL, Pointer, Size, Alignment, 0, 0, 0, 0, 0};
  char *To = (char *)dispatch(Factory, &R);
  INPUTGEN_TEST_HOOK(4);
  if (!To || __ig_error_pending())
    return;
  uint64_t Id;
  int64_t Offset;
  inputgenGPUDecodePointer((uint64_t)(uintptr_t)Pointer, &Id, &Offset);
  // In one run, or the slot of a by-value object, which has one piece.
  if (!Id || isContiguous(Factory, (uint32_t)Id, (uint64_t)Offset, Size)) {
    fill(To, Value, Size, Volatile);
    return;
  }
  for (uint64_t At = (uint64_t)Offset; Size;) {
    uint64_t Bytes = pieceLeft(Factory, (uint32_t)Id, At, Size);
    fill(objectAddress(Factory, (uint32_t)Id, At), Value, Bytes, Volatile);
    At += Bytes;
    Size -= Bytes;
  }
}

void __ig_check_segment_cast(void *Pointer) {
  // No real address carries the tag, so any value that does came from a token.
  if (inputgenGPUHasPointerTag((uint64_t)(uintptr_t)Pointer))
    fail(currentFactory(), INPUTGEN_GPU_FACTORY_ERROR_SEGMENT_CAST, 0);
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
    fail(currentFactory(), INPUTGEN_GPU_FACTORY_ERROR_TYPE, Pointer);
}

void __ig_check_global_copy(void *Source, int64_t Size, int32_t Strict) {
  if (readsInputGlobal((uint64_t)(uintptr_t)Source, (uint64_t)Size, !Strict))
    fail(currentFactory(), INPUTGEN_GPU_FACTORY_ERROR_TYPE, Source);
}

void __ig_setup_globals(void *Context, const void *Globals, uint32_t Count) {
  InputGenGPUFactoryHeader *Factory = (InputGenGPUFactoryHeader *)Context;
  if (threadIndex(Factory) != 0)
    return;
  const InputGenGPUImageGlobal *Image = (const InputGenGPUImageGlobal *)Globals;
  InputGenGPUFactoryGlobal *Table =
      (InputGenGPUFactoryGlobal *)((char *)Factory +
                                   inputgenGPUGlobalSectionOffset(
                                       Factory->NumGPUThreads,
                                       Factory->MaxObjects,
                                       Factory->PoolBytes));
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
