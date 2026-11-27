//===-- inputgen_gpu_runtime_internal.h - Shared GPU InputGen ABI ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This compiler-rt-private header is shared by the device runtime and the host
// codec.  It defines the in-memory factory and on-disk input layouts, and the
// callbacks the instrumented program calls.  The launcher uses only the public
// C++ codec API, and LLVM IR generation uses opaque runtime calls; neither
// depends directly on these representations.
//
//===----------------------------------------------------------------------===//

#ifndef INPUTGEN_GPU_RUNTIME_INTERNAL_H
#define INPUTGEN_GPU_RUNTIME_INTERNAL_H

#include <stdint.h>

#define INPUTGEN_GPU_FACTORY_VERSION 19u
#define INPUTGEN_GPU_GLOBALS_UNCHECKED 0xffffffffu
#define INPUTGEN_GPU_INPUT_MAGIC 0x494750554F424A31ULL

// Select whether callbacks fabricate input or require reconstructed input.
enum {
  INPUTGEN_MODE_GENERATE = 1,
  INPUTGEN_MODE_REPLAY = 2,
};

// A byte's mask holds its state. The first callback to touch the byte decides
// it, and it never changes afterwards: a read makes the byte input, with a
// drawn value; a scalar store or a memset makes it written first, with 0 as
// its initial value, kept as input so that a replay in which another thread
// reads it first reads that 0; a pointer load or a pointer store supplies the
// bytes itself. Records hold UNSEEN, INPUT and WRITTEN; a pointer load treats
// WRITTEN as NOT_INPUT.
enum {
  INPUTGEN_GPU_BYTE_UNSEEN = 0u,
  INPUTGEN_GPU_BYTE_INPUT = 1u,
  INPUTGEN_GPU_BYTE_NOT_INPUT = 2u,
  INPUTGEN_GPU_BYTE_WRITTEN = 3u,
  // A byte a thread is deciding: it claimed it from UNSEEN and writes its
  // data and saved input before publishing its decided state, or gives it back
  // as UNSEEN. Only the device holds it, while a callback runs; no record
  // holds it.
  INPUTGEN_GPU_BYTE_CLAIMED = 4u,
};

// Describes the launch-wide factory allocation passed as the opaque context.
// The host writes it before the launch and the device only reads it, apart
// from GlobalMismatch, which the setup kernel writes before the program runs;
// what the device writes during the program's launch is in the launch state.
typedef struct InputGenGPUFactoryHeader {
  uint32_t Version;
  uint32_t Mode;
  // The launch's teams, and threads per team, in X, Y and Z; NumGPUThreads is
  // the product of all six.
  uint32_t NumTeams[3];
  uint32_t NumThreads[3];
  uint32_t NumGPUThreads;
  // Object ids of the launch, including argument object zero.
  uint32_t MaxObjects;
  // The first capacity of every object but object zero, and the most argument
  // bytes.
  uint64_t ObjectBytes;
  // Where object 1 starts in the pool: object zero takes the bytes before it.
  // A generation reserves ObjectBytes, as the argument size is not known yet;
  // a replay reserves inputgenGPUArgumentReservation of the recorded size.
  uint64_t ArgumentReservation;
  // Generation makes integers from IntMin to IntMax and floating-point
  // multiples of 1/16 from FloatMin to FloatMax, all inclusive, from Seed.
  uint64_t Seed;
  int64_t IntMin;
  int64_t IntMax;
  double FloatMin;
  double FloatMax;
  // The input globals in the global section, after the pool. Before the
  // program's launch the setup kernel compares them with the image's own, and
  // stores here the index + 1 of the first that differs (GlobalCount + 1 when
  // the image has one more), or 0 and publishes their addresses. The host
  // starts it at INPUTGEN_GPU_GLOBALS_UNCHECKED when there are globals, so an
  // image that never checks them is caught.
  uint32_t GlobalCount;
  uint32_t GlobalMismatch;
  // The pool, which holds every object of the launch: PoolBytes of data, then
  // as many of mask and of saved input. Object zero takes its first
  // ArgumentReservation bytes; every other object is made of pieces taken
  // from the launch state's PoolTop, which its row of the piece table names.
  // An object that does not fit is error 8. An access past an object's
  // capacity in a generation is error 9 when an object of up to MaxPoolBytes
  // would hold it, else error 3.
  uint64_t PoolBytes;
  uint64_t MaxPoolBytes;
} InputGenGPUFactoryHeader;

// What the device writes during the program's launch, at a fixed offset after
// the header, so that a program overwriting the header in native replay does
// not change what the host reads. The lock orders every change to ObjectCount,
// PoolTop and the tables. A byte not yet decided is decided by the thread that
// claims it, with or without the lock: a compare-and-swap of its mask word
// from UNSEEN to CLAIMED, then its data and saved input, then a release xor of
// the word to its decided state (or back to UNSEEN). An unlocked thread claims
// within one mask word and never waits while it owns a byte; the lock's holder
// claims a whole range and may wait for an unlocked owner.
// Mask words are read with acquire (64-bit, aligned) and a row's Live and
// ObjectCount are read atomically with acquire, and a writer stores Live and
// ObjectCount with release after the row's fields. A byte's mask never changes
// once it is decided. ErrorWord and ArgumentBytes are accessed only by
// atomics.
typedef struct InputGenGPULaunchState {
  // The launch-wide lock, alone in its 128-byte line, as the state starts on
  // one: the threads waiting for it read it over and over, and the holder's
  // own reads of the state and the tables would wait behind them on a line
  // they shared.
  uint32_t Lock;
  uint32_t LockLine[31];
  // Objects of the launch, including object zero.
  uint32_t ObjectCount;
  // The first error of the launch, with the thread that reported it:
  // thread index << 32 | error code, 0 for none.
  uint64_t ErrorWord;
  // The entry function's argument bytes. A generation starts it at
  // UINT64_MAX and the first thread to start sets it; a replay starts it at
  // the recorded value. Every thread checks it is its own.
  uint64_t ArgumentBytes;
  // The largest end, rounded up to 16, that an object of the launch had to
  // hold past its pieces: every growth raises it, successful or not, and so
  // does an access across two pieces apart in the pool (error 9). The host
  // sizes a run again from it. 0 when nothing grew.
  uint64_t NeededObjectBytes;
  // Where the by-value slots start, from the factory, and the bytes of one
  // thread's slots, which the host sets from the image's
  // INPUTGEN_GPU_BYVAL_SLOTS_NAME table: thread T's slots are its
  // ByValSlotBytes of data at ByValSlotOffset + 2 * T * ByValSlotBytes, then as
  // many bytes marking each one present. 0 and 0 when the entry function takes
  // nothing by value.
  uint64_t ByValSlotOffset;
  uint64_t ByValSlotBytes;
  // The first pool byte no piece takes yet, a multiple of 16: pieces are taken
  // from here, in order, and never given back, so the pool's used bytes are
  // [0, PoolTop) of each of its three regions. The host starts it at object
  // zero's reservation in a generation, and after the recorded objects in a
  // replay.
  uint64_t PoolTop;
  // Why the pool ran out, when error 8 is the launch's first error: a new
  // object did not fit (INPUTGEN_GPU_POOL_CREATION) or an object could not
  // grow (INPUTGEN_GPU_POOL_GROWTH). Written by the thread whose error won.
  uint32_t PoolFailure;
  uint32_t Reserved;
} InputGenGPULaunchState;

enum {
  INPUTGEN_GPU_POOL_CREATION = 1u,
  INPUTGEN_GPU_POOL_GROWTH = 2u,
};

// One GPU thread's result, indexed by its thread index.
typedef struct InputGenGPUResultSlot {
  // Set by the thread when it starts. The host rejects a run some thread
  // never reached rather than reading its empty result as success.
  uint32_t Prepared;
  // The return value's INPUTGEN_GPU_VALUE_* kind, or 0 for void.
  uint32_t ResultKind;
  // The return value's 128 bits, low word first, in one canonical form per
  // kind: void has both words zero; an integer of up to 64 bits is extended
  // to 64 bits and its high word is the sign of the low word; a float, double
  // or half has its bits in the low word and nothing else; a 128-bit integer
  // fills both.
  uint64_t ResultBits[2];
  uint64_t Reserved;
} InputGenGPUResultSlot;

// One input global in a factory's global section, which follows the pool:
// GlobalCount of these, then each global's bytes at BytesOffset from the
// section's start, a multiple of 16. The setup kernel fills Address with the
// global's address in the global form, from which the host copies the bytes
// in; it leaves 0 where a kernel cannot take that address (NVPTX constant
// memory), and the host then writes the global by name.
typedef struct InputGenGPUFactoryGlobal {
  uint64_t NameHash;
  uint64_t Size;
  uint64_t BytesOffset;
  uint64_t Address;
  uint32_t AddressSpace;
  uint32_t Reserved;
} InputGenGPUFactoryGlobal;

// Row K - 1 of the launch's object table describes object K > 0 and the
// relation that created it: the pointer field, the pointer-sized bytes at
// FieldOffset in the owner object's data, whose first value points to it,
// without recording an address. ValueKind is the kind of pointer the field was
// first read as, INPUTGEN_GPU_VALUE_POINTER or
// INPUTGEN_GPU_VALUE_GLOBAL_POINTER, and so the form its address is written in
// when replay sets the field up before the program runs. Live is set once the
// program has been given a pointer to the object in this run; Key names the
// object by its path from the arguments, a mix of the owner's key and the
// field offset (object zero's is 0), and drawn values hash it, so that they do
// not depend on which thread reached the object first. Live and Key are
// runtime state: a record holds them as zero.
//
// A row of kind INPUTGEN_GPU_VALUE_BYVAL_POINTER, whose owner is object zero,
// makes a by-value object: a by-value argument's struct. Its values are drawn
// in the shared object, as any object's, and every thread reads the same ones,
// but a thread's writes go to its own slot, as a by-value parameter's do: a
// load first copies the bytes the thread's slot lacks from the shared object,
// and every access then uses the slot. The shared object is never written.
typedef struct InputGenGPUFactoryPointerRelation {
  uint32_t OwnerObject;
  uint32_t FieldOffset;
  uint32_t TargetObject;
  uint32_t TargetOffset;
  uint32_t ValueKind;
  uint32_t Live;
  uint32_t Key;
  uint32_t Reserved;
} InputGenGPUFactoryPointerRelation;

// Where the bytes of object K > 0 are, row K - 1 of the launch's piece table.
// An object is made of pieces that never move: piece 0 holds offsets
// [0, First) and piece J > 0 offsets [First * 2^(J-1), First * 2^J), where
// First is the object's first capacity, so each piece doubles what the object
// holds, apart from a last piece the pool or the largest object clips. The
// object holds offsets [0, End), the end of its last piece. Every value is in
// 16-byte units: First and End of the object, and each piece's pool offset in
// Bases, 0 for a piece not taken yet. Object zero, at pool offset 0, has no
// row. A piece's base is stored before End, with release; a reader loads End
// with acquire before the base of any piece below it.
#define INPUTGEN_GPU_MAX_PIECES 30u
typedef struct InputGenGPUObjectPieces {
  uint32_t First;
  uint32_t End;
  uint32_t Bases[INPUTGEN_GPU_MAX_PIECES];
} InputGenGPUObjectPieces;

// The piece of an object of first capacity First that holds Offset, below
// 2^32, and the offset that piece starts at. Without dividing, which a GPU does
// in many instructions and registers: for a first capacity that is a power of
// two, as the default is, from the offset's highest bit; for any other, by
// doubling, at most 29 steps. Nothing for the first piece.
static inline uint32_t inputgenGPUPieceOf(uint64_t First, uint64_t Offset,
                                          uint64_t *Start) {
  if (Offset < First) {
    *Start = 0;
    return 0;
  }
  if (!(First & (First - 1))) {
    uint32_t Piece = (uint32_t)(64 - __builtin_clzll(Offset)) -
                     (uint32_t)__builtin_ctzll(First);
    *Start = First << (Piece - 1);
    return Piece;
  }
  uint32_t Piece = 0;
  uint64_t Begin = 0, Bytes = First;
  while (Offset - Begin >= Bytes) {
    Begin += Bytes;
    Bytes = Begin;
    ++Piece;
  }
  *Start = Begin;
  return Piece;
}

enum {
  INPUTGEN_GPU_FACTORY_ERROR_NONE = 0u,
  INPUTGEN_GPU_FACTORY_ERROR_LAYOUT = 1u,
  // The launch has no object id left (--max-objects).
  INPUTGEN_GPU_FACTORY_ERROR_CAPACITY = 2u,
  INPUTGEN_GPU_FACTORY_ERROR_ACCESS = 3u,
  INPUTGEN_GPU_FACTORY_ERROR_REPLAY = 4u,
  INPUTGEN_GPU_FACTORY_ERROR_TYPE = 5u,
  // A pointer value that is not a pointer the program was given into one of
  // the launch's live objects: a token with wrong check bits, of an object not
  // given yet, or an untagged address inside the factory.
  INPUTGEN_GPU_FACTORY_ERROR_POINTER = 6u,
  // A token converted into a shared, private or constant pointer.
  INPUTGEN_GPU_FACTORY_ERROR_SEGMENT_CAST = 7u,
  // The pool has no room for a new object, or for an object to grow
  // (PoolFailure says which). The host may run again (retryConfig).
  INPUTGEN_GPU_FACTORY_ERROR_POOL = 8u,
  // An access across two pieces of an object that lie apart in the pool,
  // which no one address reaches: an underaligned access at a piece boundary.
  // Objects whose first piece holds it would, so the host may run again with
  // them (NeededObjectBytes).
  INPUTGEN_GPU_FACTORY_ERROR_OBJECT = 9u,
};

// The single definition of the factory's byte layout.  A factory is
//
//   header | launch state | result slots | object table | piece table | pool data | pool mask | pool input | globals | by-value slots
//
// with one result slot per GPU thread and MaxObjects - 1 rows in each table.
// Every object of the launch lives in the pool: its data in the data region,
// the mask of each byte PoolBytes after it, and, 2 * PoolBytes after it, the
// value each input byte had when it was first touched. Object 0, the
// arguments, starts at 0; object K > 0 is made of the pieces its row of the
// piece table names. The launch state, the piece table and the pool start at
// multiples of 16 bytes from the factory, zero-padded, and pieces,
// ArgumentReservation and PoolBytes are multiples of 16, so every object is
// 16-byte aligned, as a 128-bit access needs. The layout depends only on the
// geometry, MaxObjects and PoolBytes, which the host validates before using
// these.
static inline uint64_t inputgenGPUAlign16(uint64_t Bytes) {
  return (Bytes + 15) & ~(uint64_t)15;
}

static inline uint64_t inputgenGPULaunchStateOffset(void) {
  return inputgenGPUAlign16(sizeof(InputGenGPUFactoryHeader));
}

// Thread ThreadIndex's result slot.
static inline uint64_t inputgenGPUResultOffset(uint32_t ThreadIndex) {
  return inputgenGPULaunchStateOffset() + sizeof(InputGenGPULaunchState) +
         (uint64_t)ThreadIndex * sizeof(InputGenGPUResultSlot);
}

// The object table, right after the last result slot.
static inline uint64_t inputgenGPUTableOffset(uint32_t NumGPUThreads) {
  return inputgenGPUResultOffset(NumGPUThreads);
}

// The piece table, right after the object table, padded.
static inline uint64_t inputgenGPUPieceTableOffset(uint32_t NumGPUThreads,
                                                   uint32_t MaxObjects) {
  return inputgenGPUAlign16(inputgenGPUTableOffset(NumGPUThreads) +
                            (uint64_t)(MaxObjects - 1) *
                                sizeof(InputGenGPUFactoryPointerRelation));
}

// Where the pool's data region starts: right after the piece table.
static inline uint64_t inputgenGPUPoolOffset(uint32_t NumGPUThreads,
                                             uint32_t MaxObjects) {
  return inputgenGPUPieceTableOffset(NumGPUThreads, MaxObjects) +
         (uint64_t)(MaxObjects - 1) * sizeof(InputGenGPUObjectPieces);
}

// Where the global section starts: right after the pool's three regions.
static inline uint64_t inputgenGPUGlobalSectionOffset(uint32_t NumGPUThreads,
                                                      uint32_t MaxObjects,
                                                      uint64_t PoolBytes) {
  return inputgenGPUPoolOffset(NumGPUThreads, MaxObjects) + 3 * PoolBytes;
}

// The pool bytes a replay's object 0 takes: its arguments, rounded up to 16,
// and at least 16, so that even a function without arguments has an object.
static inline uint64_t inputgenGPUArgumentReservation(uint64_t ArgumentBytes) {
  return ArgumentBytes ? inputgenGPUAlign16(ArgumentBytes) : 16;
}

// The largest object, so that a one-past pointer fits a token's offset, and
// the largest pool.
#define INPUTGEN_GPU_MAX_OBJECT_BYTES 0xfffffff0ull
#define INPUTGEN_GPU_MAX_POOL_BYTES ((uint64_t)1 << 36)
// The most objects of a launch: a token's id field.
#define INPUTGEN_GPU_MAX_OBJECTS (1u << 26)

// The number of GPU threads a launch of Teams teams of Threads threads has,
// each given as its X, Y and Z extents; 0 when an extent is 0 or the total
// does not fit in 32 bits.
static inline uint32_t inputgenGPUThreadCount(const uint32_t Teams[3],
                                              const uint32_t Threads[3]) {
  uint64_t Count = 1;
  for (int I = 0; I < 6; ++I) {
    uint32_t Extent = I < 3 ? Teams[I] : Threads[I - 3];
    if (!Extent || Count * Extent > UINT32_MAX)
      return 0;
    Count *= Extent;
  }
  return (uint32_t)Count;
}

// The index of the GPU thread with IDs Thread in team Team, team-major and
// row-major in each: X varies fastest. A one-dimensional launch gives
// Team[0] * Threads[0] + Thread[0]. UINT64_MAX when an ID is outside its
// extent, so that a thread the factory does not describe gets no slot.
static inline uint64_t inputgenGPUThreadIndex(const uint32_t Teams[3],
                                              const uint32_t Threads[3],
                                              const uint32_t Team[3],
                                              const uint32_t Thread[3]) {
  for (int I = 0; I < 3; ++I)
    if (Team[I] >= Teams[I] || Thread[I] >= Threads[I])
      return UINT64_MAX;
  uint64_t TeamIndex =
      ((uint64_t)Team[2] * Teams[1] + Team[1]) * Teams[0] + Team[0];
  uint64_t ThreadInTeam =
      ((uint64_t)Thread[2] * Threads[1] + Thread[1]) * Threads[0] + Thread[0];
  return TeamIndex * Threads[0] * Threads[1] * Threads[2] + ThreadInTeam;
}

// The key of an object reached through the field at FieldOffset of an object
// with key OwnerKey.
static inline uint32_t inputgenGPUObjectKey(uint32_t OwnerKey,
                                            uint32_t FieldOffset) {
  uint64_t Z = ((uint64_t)OwnerKey << 32 | FieldOffset) + 0x9e3779b97f4a7c15ULL;
  Z = (Z ^ (Z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  Z = (Z ^ (Z >> 27)) * 0x94d049bb133111ebULL;
  return (uint32_t)(Z ^ (Z >> 31));
}

// A pointer into a factory object, as the generate image gives it to the
// program in generate and in checked replay. Native replay gives real
// addresses.
//
//   bits 63:62  tag, 01. Only 01 is ever made; values with 00, 10 or 11 are
//               real addresses, so a later scheme may claim 10 or 11.
//   bits 61:36  object id: the object's index in the launch's object table,
//               the same in every thread, so a pointer handed to another
//               thread reaches the same object.
//   bits 35:33  check bits, 101. Arithmetic whose offset leaves its field
//               carries into them or borrows from them.
//   bits 32:0   offset, biased by 2^32: offsets from -2^32 to 2^32 - 1. At
//               offset 0 the low 32 bits are zero, so a pointer's alignment is
//               its offset's, and pointers into one object compare and
//               subtract as their offsets, one-past and negative ones too.
//
// Limits it sets: at most 2^26 objects in a launch (INPUTGEN_GPU_MAX_OBJECTS),
// which the host checks, and an offset within +-4 GiB, which holds
// every object up to the largest --object-bytes (0xfffffff0) and its one-past
// pointer. Arithmetic that moves the id field without changing the check bits
// lands in another object unnoticed: equal offsets of adjacent ids are 2^36
// bytes (64 GiB) apart.
//
// A token's alignment is its offset's, while the object behind it is only
// 16-byte aligned, so accesses check alignment on the offset and claim at most
// 16 bytes of alignment.
//
// Telling it from real addresses. NVPTX generic addresses lie below 2^49, the
// widest CUDA virtual address. On AMDGPU, global addresses are canonical (bits
// 63:47 all equal), and the LDS and private apertures are named by their top 16
// bits, read from hardware registers (AMDGPUUsage, "Address Spaces"). So no
// documented address starts with 01, and each thread checks when it starts
// that a shared and a local address of its own do not either.
//
// An object's pieces never move during a launch, so the real address a
// callback gives an access stays valid for that access, whichever thread runs
// next and whatever grows meanwhile.
#define INPUTGEN_GPU_POINTER_TAG 1ull
#define INPUTGEN_GPU_POINTER_ID_BITS 26u
#define INPUTGEN_GPU_POINTER_CHECK 5ull
#define INPUTGEN_GPU_POINTER_OFFSET_BITS 33u
#define INPUTGEN_GPU_POINTER_OFFSET_BIAS ((int64_t)1 << 32)

// Whether Value carries the tag.
static inline int inputgenGPUHasPointerTag(uint64_t Value) {
  return Value >> 62 == INPUTGEN_GPU_POINTER_TAG;
}

// The token of Offset in object Id. Id is below INPUTGEN_GPU_MAX_OBJECTS
// and Offset within the offset field's range.
static inline uint64_t inputgenGPUEncodePointer(uint64_t Id, int64_t Offset) {
  return INPUTGEN_GPU_POINTER_TAG << 62 |
         Id << (INPUTGEN_GPU_POINTER_OFFSET_BITS + 3) |
         INPUTGEN_GPU_POINTER_CHECK << INPUTGEN_GPU_POINTER_OFFSET_BITS |
         (uint64_t)(Offset + INPUTGEN_GPU_POINTER_OFFSET_BIAS);
}

// The object id and offset of a tagged Value, or 0 when its check bits are
// wrong.
static inline int inputgenGPUDecodePointer(uint64_t Value, uint64_t *Id,
                                           int64_t *Offset) {
  if ((Value >> INPUTGEN_GPU_POINTER_OFFSET_BITS & 7) !=
      INPUTGEN_GPU_POINTER_CHECK)
    return 0;
  *Id = Value >> (INPUTGEN_GPU_POINTER_OFFSET_BITS + 3) &
        ((1ull << INPUTGEN_GPU_POINTER_ID_BITS) - 1);
  *Offset = (int64_t)(Value &
                      (((uint64_t)1 << INPUTGEN_GPU_POINTER_OFFSET_BITS) - 1)) -
            INPUTGEN_GPU_POINTER_OFFSET_BIAS;
  return 1;
}

// Begins the on-disk input record and fixes replay-compatible geometry. The
// first ObjectCount - 1 rows of the object table follow, with Live, Key and
// Reserved zero. Then, for each object in id order, two uint64_t, multiples of
// 16: its capacity, the bytes a replay gives it, and its recorded extent, the
// end of its last INPUT or WRITTEN byte, rounded up, or 0; then that many bytes
// of data and then of mask, each input or written-first byte with its mask and
// saved value, every other byte zero. Object zero's capacity is its argument
// reservation (inputgenGPUArgumentReservation); a by-value object's is the
// whole object the generation made for its struct; any other object's is the
// end of its last byte the run decided, of any state (a pointer field too),
// rounded up, and at least 16. A record never holds an address or a place.
typedef struct InputGenGPUInputFileHeader {
  uint64_t Magic;
  uint64_t Unused;
  uint32_t Version;
  uint32_t NumTeams[3];
  uint32_t NumThreads[3];
  uint32_t ObjectCount;
  uint64_t ArgumentBytes;
  // The seed and ranges the input was generated with, to generate it again.
  uint64_t Seed;
  int64_t IntMin;
  int64_t IntMax;
  double FloatMin;
  double FloatMax;
  // The input globals, which follow the objects: each is an
  // InputGenGPURecordGlobal, its name padded with zeros to a multiple of 8
  // bytes, and its bytes padded the same way.
  uint32_t GlobalCount;
  uint32_t Reserved;
} InputGenGPUInputFileHeader;

typedef struct InputGenGPURecordGlobal {
  uint64_t Size;
  uint32_t NameBytes;
  uint32_t AddressSpace;
} InputGenGPURecordGlobal;

// Stable InputGen GPU value kinds, of accessed values and of results.  Do not
// use llvm::Type::TypeID values here: they are an implementation detail of LLVM
// C++ and can change independently of this device ABI.
enum {
  INPUTGEN_GPU_VALUE_INTEGER = 1,
  INPUTGEN_GPU_VALUE_FLOAT = 2,
  INPUTGEN_GPU_VALUE_DOUBLE = 3,
  INPUTGEN_GPU_VALUE_POINTER = 4,
  // A pointer of the global address space (AS1). On a field's first touch the
  // runtime writes such a pointer in the global form, which only NVPTX
  // distinguishes from the generic one.
  INPUTGEN_GPU_VALUE_GLOBAL_POINTER = 5,
  // An IEEE half, generated from the floating-point range: a multiple of 1/16
  // that half holds exactly.
  INPUTGEN_GPU_VALUE_HALF = 6,
  // A 128-bit integer, generated from the integer range and sign-extended.
  INPUTGEN_GPU_VALUE_INTEGER128 = 7,
  // The generic pointer to a by-value argument's struct, which __ig_entry
  // loads from object zero: its first touch makes a by-value object (see the
  // object table). Only that load has it; a field records it.
  INPUTGEN_GPU_VALUE_BYVAL_POINTER = 8,
  // Added to INPUTGEN_GPU_VALUE_INTEGER on a load the pass found reading one
  // of two consecutive elements bounding a loop, such as CSR row offsets
  // A[i] and A[i + 1]: generation makes such an array ascending. Only for
  // loads; no result or record holds it.
  INPUTGEN_GPU_VALUE_ASCENDING = 0x100,
  // Added to INPUTGEN_GPU_VALUE_INTEGER on a load whose hint comes from the
  // constants the program compares it against: generation takes the hint's
  // values even outside the integer range when the hint has none inside it.
  // Only for loads; never together with INPUTGEN_GPU_VALUE_ASCENDING.
  INPUTGEN_GPU_VALUE_EXACT_HINT = 0x200,
  // Added with INPUTGEN_GPU_VALUE_EXACT_HINT when the hint holds every value
  // the program may hold there, as a C bool's 0 and 1 or a !range: the value
  // read, whoever gave its bytes, must lie in it (error 5 otherwise).
  INPUTGEN_GPU_VALUE_LEGAL = 0x400,
  // Added to INPUTGEN_GPU_VALUE_INTEGER on a load each of whose bytes is a C
  // bool: each is drawn as 0 or 1 and must be 0 or 1 when read (error 5).
  INPUTGEN_GPU_VALUE_BOOL_BYTES = 0x800,
};

// By-value arguments. The generate image exports a table named
// INPUTGEN_GPU_BYVAL_SLOTS_NAME with one entry per by-value argument of the
// entry function, in argument order, and hands it to __ig_set_byval_slots:
// where the argument's pointer is in object zero, where its slot is in a
// thread's slots, a multiple of 16, and the struct's size. A program that
// takes nothing by value has no table. The host reads it to reserve the slots.
#define INPUTGEN_GPU_BYVAL_SLOTS_NAME "__ig_byval_slots"

typedef struct InputGenGPUByValSlot {
  uint64_t ArgumentOffset;
  uint64_t SlotOffset;
  uint64_t Size;
} InputGenGPUByValSlot;

// Input globals. A global the program may read as input, one clang marked
// externally_initialized (CUDA's __device__ and __constant__) whose initializer
// is all zeros and that no code the entry reaches may write, is generated on
// the host before the launch and written into the real global, in every mode.
// The pass describes each one in the generate image as the byte array named
// INPUTGEN_GPU_GLOBAL_LAYOUT_NAME: a layout header, then per global an entry,
// its name padded with zeros to a multiple of 8 bytes, and its runs. LLVM
// cannot include this header, so inputgen_gpu_globals.ll pins the pass's bytes
// and global-generation.cpp this format: change both together.
#define INPUTGEN_GPU_GLOBAL_LAYOUT_NAME "__ig_global_layout"
#define INPUTGEN_GPU_GLOBAL_LAYOUT_MAGIC 0x4C47474Cu /* "LGGL" */
#define INPUTGEN_GPU_GLOBAL_LAYOUT_VERSION 1u

typedef struct InputGenGPUGlobalLayoutHeader {
  uint32_t Magic;
  uint32_t Version;
  uint32_t GlobalCount;
  uint32_t Reserved;
} InputGenGPUGlobalLayoutHeader;

typedef struct InputGenGPUGlobalLayoutEntry {
  // The global's size in bytes, its name's length, and its address space.
  uint64_t Size;
  uint32_t NameBytes;
  uint32_t AddressSpace;
  uint32_t RunCount;
  uint32_t Reserved;
} InputGenGPUGlobalLayoutEntry;

// Count elements of Size bytes and kind Kind (INPUTGEN_GPU_VALUE_*: integer,
// float, double, pointer, half or 128-bit integer) at Offset, Offset + Stride,
// and so on. An integer element is also kept from RangeMin to RangeMax, both
// inclusive, which the pass takes from the !range metadata of the field's
// loads: a value outside would make such a load poison. INT64_MIN to INT64_MAX
// is no range. Bytes no run covers, and pointer elements, are zero.
typedef struct InputGenGPUGlobalLayoutRun {
  uint64_t Offset;
  uint64_t Stride;
  uint32_t Count;
  uint32_t Kind;
  uint32_t Size;
  uint32_t Reserved;
  int64_t RangeMin;
  int64_t RangeMax;
} InputGenGPUGlobalLayoutRun;

// What the generate image tells the runtime about its input globals, so that a
// pointer read from one is error 5 (TYPE): a generated global holds no pointer.
// The pass emits a table of these in global memory and passes it to
// __ig_set_input_globals; Address is the global's generic address.
typedef struct InputGenGPUInputGlobal {
  uint64_t Address;
  uint64_t Size;
  // The global's pointer fields, as runs of PointerRunCount, or 0 and 0.
  uint64_t PointerRuns;
  uint32_t PointerRunCount;
  uint32_t Reserved;
} InputGenGPUInputGlobal;

// Count pointer fields of Size bytes at Offset, Offset + Stride, and so on.
typedef struct InputGenGPUPointerRun {
  uint64_t Offset;
  uint64_t Stride;
  uint32_t Count;
  uint32_t Size;
} InputGenGPUPointerRun;

// The 64-bit FNV-1a hash of a global's name, which identifies it on the device,
// where the replay setup compares it with the hash the pass compiled in.
static inline uint64_t inputgenGPUNameHash(const char *Name, uint64_t Bytes) {
  uint64_t Hash = 0xcbf29ce484222325ULL;
  for (uint64_t I = 0; I < Bytes; ++I) {
    Hash ^= (unsigned char)Name[I];
    Hash *= 0x100000001b3ULL;
  }
  return Hash;
}

#ifdef __cplusplus
extern "C" {
#endif

// Marks this GPU thread's result slot prepared, checks the image's argument
// size and returns object zero, which every thread of the launch shares.
void *__ig_prepare_thread(void *Context, uint64_t ArgumentBytes);
// Records one non-void user-function result, of kind INPUTGEN_GPU_VALUE_*, in
// the current thread's result slot, as its low and high words in the slot's
// canonical form.
void __ig_store_result(uint64_t Low, uint64_t High, uint32_t Kind);
// One of an image's input globals, as its setup kernel passes them to
// __ig_setup_globals: Address is its generic address, or 0 where a kernel
// cannot write it (NVPTX constant memory), which the host writes by name.
typedef struct InputGenGPUImageGlobal {
  uint64_t NameHash;
  uint64_t Size;
  uint64_t Address;
} InputGenGPUImageGlobal;

// The setup kernel's work, done by GPU thread 0 alone: checks that the image's
// Count input globals are the factory's, each by name hash and size, and puts
// each one's address, in the global form, in the factory's global table for
// the host to write. On the first difference it stores the factory entry's
// index + 1 in GlobalMismatch, or GlobalCount + 1 when the image has an input
// global the factory lacks, and gives no address. Uses only Context, so the
// replay image can call it.
void __ig_setup_globals(void *Context, const void *Globals, uint32_t Count);
// Gives the runtime the generate image's input globals, Count entries at
// Table. The entry kernel calls it first; every thread passes the same.
void __ig_set_input_globals(const void *Table, uint32_t Count);
// The image's by-value slots (INPUTGEN_GPU_BYVAL_SLOTS_NAME), Count of them;
// __ig_entry calls it first when the entry function takes anything by value.
void __ig_set_byval_slots(const void *Table, uint32_t Count);
// Error 5 when the Size bytes at Pointer, about to be read as a pointer,
// overlap an input global.
void __ig_check_global_pointer_load(void *Pointer, int64_t Size);
// Error 5 when the Size bytes at Source, about to be copied, overlap an input
// global: any of its bytes when Strict, as when the copy may be read as a
// pointer, and otherwise one of its pointer fields.
void __ig_check_global_copy(void *Source, int64_t Size, int32_t Strict);
// Reports whether any GPU thread of the launch has recorded a callback error.
int32_t __ig_error_pending(void);
// The replay image's kernels call the next three and no other function.
//
// Writes the first value of every recorded pointer field of the launch, in
// GPU thread 0 alone. Called in a launch of its own, before the one that runs
// the program.
void __ig_write_pointer_fields(void *Context);
// Finds this GPU thread's result slot in a replay factory, marks it prepared
// and checks the image's argument size. Returns object zero and stores the
// slot in *Slot, or returns null.
void *__ig_prepare_replay(void *Context, uint64_t ArgumentBytes, void **Slot);
// Stores the program's result in the slot __ig_prepare_replay gave.
void __ig_store_replay_result(void *Slot, uint64_t Low, uint64_t High,
                              uint32_t Kind);
// The memory callbacks take the generic address of the access and, as
// PointerAS, the address space the program accessed it through. The pass calls
// them only for generic and global memory, so the address alone decides what is
// checked and PointerAS is unused today; it is kept for objects placed in other
// address spaces later.
//
// Replaces a factory-backed load address with checked object data memory.
// A value generated for the load prefers HintMin to HintMax, the values the
// pass expects its uses to want; INT64_MIN to INT64_MAX is no preference.
// Candidates, CandidateCount signed values in ascending order, are the
// constants the load is compared against; null and 0 is none. C++ callers,
// the host tests, may leave out a load's candidates.
#ifdef __cplusplus
#define INPUTGEN_GPU_NO_CANDIDATES = nullptr
#define INPUTGEN_GPU_NO_CANDIDATE_COUNT = 0
#else
#define INPUTGEN_GPU_NO_CANDIDATES
#define INPUTGEN_GPU_NO_CANDIDATE_COUNT
#endif
void *__ig_pre_load(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                    int64_t Alignment, int32_t ValueKind, int64_t HintMin,
                    int64_t HintMax,
                    const int64_t *Candidates INPUTGEN_GPU_NO_CANDIDATES,
                    int32_t CandidateCount INPUTGEN_GPU_NO_CANDIDATE_COUNT);
// Replaces a factory-backed store address with checked object data memory.
void *__ig_pre_store(void *Pointer, int32_t PointerAS, int64_t ValueSize,
                     int64_t Alignment, int32_t ValueKind);
// The generate image's memset, which the runtime checks, marks and writes
// itself (an object's range may lie in pieces apart in the pool). The range
// must lie wholly outside the factory or wholly in one object's data, at an
// offset that is a multiple of Alignment.
void __ig_memset(void *Pointer, int32_t PointerAS, int32_t Value, uint64_t Size,
                 uint64_t Alignment, int32_t Volatile);
// Error 7 when a pointer the program converts into a shared, private or
// constant pointer is a token.
void __ig_check_segment_cast(void *Pointer);

#ifdef __cplusplus
}
#endif

#endif
