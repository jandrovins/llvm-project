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

#define INPUTGEN_GPU_FACTORY_VERSION 16u
#define INPUTGEN_GPU_GLOBALS_UNCHECKED 0xffffffffu
#define INPUTGEN_GPU_INPUT_MAGIC 0x494750554F424A31ULL

// Select whether callbacks fabricate input or require reconstructed input.
enum {
  INPUTGEN_MODE_GENERATE = 1,
  INPUTGEN_MODE_REPLAY = 2,
};

// A byte's mask holds its state. The first callback to touch the byte decides
// it, and it never changes afterwards: a read makes the byte input, while a
// store or a pointer load supplies the bytes itself. Records hold only
// INPUTGEN_GPU_BYTE_UNSEEN and INPUTGEN_GPU_BYTE_INPUT.
enum {
  INPUTGEN_GPU_BYTE_UNSEEN = 0u,
  INPUTGEN_GPU_BYTE_INPUT = 1u,
  INPUTGEN_GPU_BYTE_NOT_INPUT = 2u,
};

// Describes the launch-wide factory allocation passed as the opaque context.
typedef struct InputGenGPUFactoryHeader {
  uint32_t Version;
  uint32_t Mode;
  // The launch's teams, and threads per team, in X, Y and Z; NumGPUThreads is
  // the product of all six.
  uint32_t NumTeams[3];
  uint32_t NumThreads[3];
  uint32_t NumGPUThreads;
  // Object ids per GPU thread, including argument object zero.
  uint32_t ObjectsPerThread;
  // A new object's initial capacity, and the most argument bytes.
  uint64_t ObjectBytes;
  // Generation gives GPU thread I the seed Seed + I, and makes integers from
  // IntMin to IntMax and floating-point multiples of 1/16 from FloatMin to
  // FloatMax, all inclusive.
  uint64_t Seed;
  int64_t IntMin;
  int64_t IntMax;
  double FloatMin;
  double FloatMax;
  // The input globals in the global section, after the last slice. Before
  // the program's launch the setup kernel compares them with the image's own,
  // and stores here the index + 1 of the first that differs (GlobalCount + 1
  // when the image has one more), or 0 and publishes their addresses. The host
  // starts it at INPUTGEN_GPU_GLOBALS_UNCHECKED when there are globals, so an
  // image that never checks them is caught.
  uint32_t GlobalCount;
  uint32_t GlobalMismatch;
  // The pool, which holds every object of every thread: PoolBytes of data,
  // then as many of mask and of saved input. PoolTop is the end of its used
  // part, where every block is taken, by an atomic add from any thread. A
  // request past PoolBytes is error 8 and leaves PoolTop past it; the run is
  // then over, and 64 bits keep PoolTop from wrapping. An object grows up to
  // MaxPoolBytes; an access ending past that is error 3.
  uint64_t PoolBytes;
  uint64_t MaxPoolBytes;
  uint64_t PoolTop;
} InputGenGPUFactoryHeader;

// One input global in a factory's global section, which follows the last
// slice: GlobalCount of these, then each global's bytes at BytesOffset from
// the section's start, a multiple of 16. The setup kernel fills Address with
// the global's address in the global form, from which the host copies the
// bytes in; it leaves 0 where a kernel cannot take that address (NVPTX
// constant memory), and the host then writes the global by name.
typedef struct InputGenGPUFactoryGlobal {
  uint64_t NameHash;
  uint64_t Size;
  uint64_t BytesOffset;
  uint64_t Address;
  uint32_t AddressSpace;
  uint32_t Reserved;
} InputGenGPUFactoryGlobal;

// Connects one pointer field, the pointer-sized bytes at FieldOffset in the
// owner object's data, to a target object without recording an address. It
// describes the field's first value: ValueKind is the kind of pointer the field
// was first read as, INPUTGEN_GPU_VALUE_POINTER or
// INPUTGEN_GPU_VALUE_GLOBAL_POINTER, and so the form its address is written in
// when replay sets the field up before the program runs.
//
// Live, Base and Capacity belong to the table, not to their own row: row K - 1
// describes object K, whatever relation the row holds. Live is set once a
// relation, in any row, has given the program a pointer to object K in this
// run, so that only an object the program has been given counts as live. It is
// runtime state: a record holds it as zero. Base is where object K's data
// starts in the pool, in 16-byte units, and Capacity how many bytes it has
// there, a nonzero multiple of 16 of at most INPUTGEN_GPU_MAX_OBJECT_BYTES. A
// record holds each live object's Capacity and Base zero: the host packs
// objects again (inputgenGPUPackObjects).
typedef struct InputGenGPUFactoryPointerRelation {
  uint32_t OwnerObject;
  uint32_t FieldOffset;
  uint32_t TargetObject;
  uint32_t TargetOffset;
  uint32_t ValueKind;
  uint32_t Live;
  uint32_t Base;
  uint32_t Capacity;
} InputGenGPUFactoryPointerRelation;

enum {
  INPUTGEN_GPU_FACTORY_ERROR_NONE = 0u,
  INPUTGEN_GPU_FACTORY_ERROR_LAYOUT = 1u,
  INPUTGEN_GPU_FACTORY_ERROR_CAPACITY = 2u,
  INPUTGEN_GPU_FACTORY_ERROR_ACCESS = 3u,
  INPUTGEN_GPU_FACTORY_ERROR_REPLAY = 4u,
  INPUTGEN_GPU_FACTORY_ERROR_TYPE = 5u,
  // A pointer value that is not a pointer the program was given into one of
  // this thread's live objects: a token with wrong check bits, of another
  // thread's object or of one not given yet, or an untagged address inside the
  // factory.
  INPUTGEN_GPU_FACTORY_ERROR_POINTER = 6u,
  // A token converted into a shared, private or constant pointer.
  INPUTGEN_GPU_FACTORY_ERROR_SEGMENT_CAST = 7u,
  // The pool has no room for a new or growing object. A larger pool fixes it,
  // so the host may run again with one.
  INPUTGEN_GPU_FACTORY_ERROR_POOL = 8u,
};

// Records one GPU thread's fixed slice, allocator state, and return value.
typedef struct InputGenGPUFactorySliceHeader {
  // Set by the thread that prepared this slice. The host rejects a slice no
  // thread reached rather than reading its empty result as success.
  uint32_t Prepared;
  uint32_t Error;
  // Includes object zero. Each later object has one relation.
  uint32_t ObjectCount;
  // The return value's INPUTGEN_GPU_VALUE_* kind, or 0 for void.
  uint32_t ResultKind;
  uint64_t ArgumentBytes;
  // The return value's 128 bits, low word first, in one canonical form per
  // kind: void has both words zero; an integer of up to 64 bits is extended
  // to 64 bits and its high word is the sign of the low word; a float, double
  // or half has its bits in the low word and nothing else; a 128-bit integer
  // fills both. A record holds zero here.
  uint64_t ResultBits[2];
  // Where object 0, the arguments, starts in the pool. A record holds zero
  // here.
  uint64_t ArgumentBase;
} InputGenGPUFactorySliceHeader;

// The single definition of the factory's byte layout.  A factory is
//
//   header | slice 0 | ... | slice N-1 | pool data | pool mask | pool input | globals
//
// and a slice is its header and its table of ObjectsPerThread - 1 rows. Every
// object of every thread lives in the pool, which a launch shares: its data at
// its base in the data region, the mask of each byte PoolBytes after it, and,
// 2 * PoolBytes after it, the value each input byte had when it was first read.
// Object 0, the arguments, is at the slice's ArgumentBase with ArgumentBytes:
// in a generation, thread I's is at I * ObjectBytes, before every block the
// pool hands out; in a replay, where the record's objects are packed, it takes
// inputgenGPUArgumentReservation bytes. Slices and the pool start at
// multiples of 16 bytes from the factory, zero-padded, and PoolBytes and every
// base are multiples of 16, so every object is 16-byte aligned, as a 128-bit
// access needs. The layout depends only on the geometry, ObjectsPerThread and
// PoolBytes, which the host validates before using these.
static inline uint64_t inputgenGPUAlign16(uint64_t Bytes) {
  return (Bytes + 15) & ~(uint64_t)15;
}

// Bytes of one slice.
static inline uint64_t inputgenGPUSliceBytes(uint32_t ObjectsPerThread) {
  return inputgenGPUAlign16(sizeof(InputGenGPUFactorySliceHeader) +
                            (uint64_t)(ObjectsPerThread - 1) *
                                sizeof(InputGenGPUFactoryPointerRelation));
}

// Slice ThreadIndex's offset in the factory. Slice 0 starts right after the
// factory header, padded; a record holds the slices from there.
static inline uint64_t inputgenGPUSliceOffset(uint32_t ObjectsPerThread,
                                              uint32_t ThreadIndex) {
  return inputgenGPUAlign16(sizeof(InputGenGPUFactoryHeader)) +
         (uint64_t)ThreadIndex * inputgenGPUSliceBytes(ObjectsPerThread);
}

// Where the pool's data region starts: right after the last slice.
static inline uint64_t inputgenGPUPoolOffset(uint32_t ObjectsPerThread,
                                             uint32_t NumGPUThreads) {
  return inputgenGPUSliceOffset(ObjectsPerThread, NumGPUThreads);
}

// Where the global section starts: right after the pool's three regions.
static inline uint64_t inputgenGPUGlobalSectionOffset(uint32_t ObjectsPerThread,
                                                      uint32_t NumGPUThreads,
                                                      uint64_t PoolBytes) {
  return inputgenGPUPoolOffset(ObjectsPerThread, NumGPUThreads) + 3 * PoolBytes;
}

// The pool bytes object 0 takes: its arguments, rounded up to 16, and at least
// 16, so that even a function without arguments has an object of its own.
static inline uint64_t inputgenGPUArgumentReservation(uint64_t ArgumentBytes) {
  return ArgumentBytes ? inputgenGPUAlign16(ArgumentBytes) : 16;
}

// The largest object, so that a one-past pointer fits a token's offset, and
// the largest pool, whose bases are 32-bit counts of 16 bytes.
#define INPUTGEN_GPU_MAX_OBJECT_BYTES 0xfffffff0ull
#define INPUTGEN_GPU_MAX_POOL_BYTES ((uint64_t)1 << 36)

// The relation table comes right after the slice header. Each object after the
// first has one relation.
static inline InputGenGPUFactoryPointerRelation *
inputgenGPURelations(const InputGenGPUFactorySliceHeader *Slice) {
  return (InputGenGPUFactoryPointerRelation *)(Slice + 1);
}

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

// The slice index of the GPU thread with IDs Thread in team Team, team-major
// and row-major in each: X varies fastest. A one-dimensional launch gives
// Team[0] * Threads[0] + Thread[0]. UINT64_MAX when an ID is outside its
// extent, so that a thread the factory does not describe gets no slice.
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

// Bytes of an object's data that are usable: object 0 holds just the
// arguments; object K has its row's Capacity.
static inline uint64_t
inputgenGPUObjectCapacity(const InputGenGPUFactorySliceHeader *Slice,
                          uint32_t ObjectIndex) {
  return ObjectIndex == 0 ? Slice->ArgumentBytes
                          : inputgenGPURelations(Slice)[ObjectIndex - 1].Capacity;
}

// Where an object's data starts in the pool.
static inline uint64_t
inputgenGPUObjectBase(const InputGenGPUFactorySliceHeader *Slice,
                      uint32_t ObjectIndex) {
  return ObjectIndex == 0
             ? Slice->ArgumentBase
             : (uint64_t)inputgenGPURelations(Slice)[ObjectIndex - 1].Base * 16;
}

// Places a slice's live objects from pool offset Start as a record has them:
// object 0 first, then each object in id order, one after the other, each at
// its Capacity. Gives where the next slice's objects start, or UINT64_MAX when
// a Capacity is not a nonzero multiple of 16 of at most
// INPUTGEN_GPU_MAX_OBJECT_BYTES or the objects pass INPUTGEN_GPU_MAX_POOL_BYTES.
static inline uint64_t
inputgenGPUPackObjects(InputGenGPUFactorySliceHeader *Slice, uint64_t Start) {
  Slice->ArgumentBase = Start;
  uint64_t Top = Start + inputgenGPUArgumentReservation(Slice->ArgumentBytes);
  for (uint32_t I = 0; I + 1 < Slice->ObjectCount; ++I) {
    InputGenGPUFactoryPointerRelation *Row = &inputgenGPURelations(Slice)[I];
    if (!Row->Capacity || Row->Capacity % 16 ||
        Row->Capacity > INPUTGEN_GPU_MAX_OBJECT_BYTES ||
        Top > INPUTGEN_GPU_MAX_POOL_BYTES)
      return UINT64_MAX;
    Row->Base = (uint32_t)(Top / 16);
    Top += Row->Capacity;
  }
  return Top <= INPUTGEN_GPU_MAX_POOL_BYTES ? Top : UINT64_MAX;
}

// A pointer into a factory object, as the generate image gives it to the
// program in generate and in checked replay. Native replay gives real
// addresses.
//
//   bits 63:62  tag, 01. Only 01 is ever made; values with 00, 10 or 11 are
//               real addresses, so a later scheme may claim 10 or 11.
//   bits 61:36  object id, ThreadIndex * ObjectsPerThread + ObjectIndex,
//               unique in the launch, so a pointer handed to another thread
//               names an object that thread does not own.
//   bits 35:33  check bits, 101. Arithmetic whose offset leaves its field
//               carries into them or borrows from them.
//   bits 32:0   offset, biased by 2^32: offsets from -2^32 to 2^32 - 1. At
//               offset 0 the low 32 bits are zero, so a pointer's alignment is
//               its offset's, and pointers into one object compare and
//               subtract as their offsets, one-past and negative ones too.
//
// Limits it sets: at most 2^26 object slots in a launch, which the host checks
// for generate and checked replay, and an offset within +-4 GiB, which holds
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
// Room for later: an allocator can map the id through a table to an owner,
// base and size, and a token keeps naming its object when the object grows or
// moves, downwards through negative offsets.
#define INPUTGEN_GPU_POINTER_TAG 1ull
#define INPUTGEN_GPU_POINTER_ID_BITS 26u
#define INPUTGEN_GPU_POINTER_CHECK 5ull
#define INPUTGEN_GPU_POINTER_OFFSET_BITS 33u
#define INPUTGEN_GPU_POINTER_OFFSET_BIAS ((int64_t)1 << 32)
#define INPUTGEN_GPU_MAX_OBJECT_SLOTS (1ull << INPUTGEN_GPU_POINTER_ID_BITS)

// Whether Value carries the tag.
static inline int inputgenGPUHasPointerTag(uint64_t Value) {
  return Value >> 62 == INPUTGEN_GPU_POINTER_TAG;
}

// The token of Offset in object Id. Id is below INPUTGEN_GPU_MAX_OBJECT_SLOTS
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
        (INPUTGEN_GPU_MAX_OBJECT_SLOTS - 1);
  *Offset = (int64_t)(Value &
                      (((uint64_t)1 << INPUTGEN_GPU_POINTER_OFFSET_BITS) - 1)) -
            INPUTGEN_GPU_POINTER_OFFSET_BIAS;
  return 1;
}

// Begins the on-disk input record and fixes replay-compatible geometry. Every
// slice follows, laid out as in the factory and holding what replay starts
// from: its counts, live relations and capacities. Then come the data and the
// masks of every live object, packed by inputgenGPUPackObjects from offset 0,
// slice after slice: each input byte with its mask, every other byte zero.
// Bases are zero, so a record never holds an address or a place.
typedef struct InputGenGPUInputFileHeader {
  uint64_t Magic;
  uint64_t ObjectBytes;
  uint32_t Version;
  uint32_t NumTeams[3];
  uint32_t NumThreads[3];
  uint32_t ObjectsPerThread;
  // The seed and ranges the input was generated with, to generate it again.
  uint64_t Seed;
  int64_t IntMin;
  int64_t IntMax;
  double FloatMin;
  double FloatMax;
  // The input globals, which follow the slices: each is an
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

// Initializes or validates this GPU thread's slice and returns object zero.
void *__ig_prepare_thread(void *Context, uint64_t ArgumentBytes);
// Records one non-void user-function result, of kind INPUTGEN_GPU_VALUE_*, in
// the current slice header, as its low and high words in the slice header's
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
// Error 5 when the Size bytes at Pointer, about to be read as a pointer,
// overlap an input global.
void __ig_check_global_pointer_load(void *Pointer, int64_t Size);
// Error 5 when the Size bytes at Source, about to be copied, overlap an input
// global: any of its bytes when Strict, as when the copy may be read as a
// pointer, and otherwise one of its pointer fields.
void __ig_check_global_copy(void *Source, int64_t Size, int32_t Strict);
// Reports whether the current GPU thread has recorded a callback error.
int32_t __ig_error_pending(void);
// The replay image's kernels call the next three and no other function.
//
// Writes the first value of every recorded pointer field of this GPU thread's
// slice. Called in a launch of its own, before the one that runs the program.
void __ig_write_pointer_fields(void *Context);
// Finds this GPU thread's slice in a replay factory, marks it prepared and
// checks the image's argument size. Returns object zero and stores the slice in
// *Slice, or returns null.
void *__ig_prepare_replay(void *Context, uint64_t ArgumentBytes, void **Slice);
// Stores the program's result in the slice __ig_prepare_replay gave.
void __ig_store_replay_result(void *Slice, uint64_t Low, uint64_t High,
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
// Checks the Size bytes a memset is about to write and marks them written.
// The range must lie wholly outside the factory or wholly in one object's data,
// at an offset that is a multiple of Alignment. Returns the address the memset
// writes through. C++ callers, the host tests, may leave out the alignment.
#ifdef __cplusplus
#define INPUTGEN_GPU_NO_ALIGNMENT = 1
#else
#define INPUTGEN_GPU_NO_ALIGNMENT
#endif
void *__ig_pre_memset(void *Pointer, int32_t PointerAS, uint64_t Size,
                      uint64_t Alignment INPUTGEN_GPU_NO_ALIGNMENT);
// Error 7 when a pointer the program converts into a shared, private or
// constant pointer is a token.
void __ig_check_segment_cast(void *Pointer);

#ifdef __cplusplus
}
#endif

#endif
