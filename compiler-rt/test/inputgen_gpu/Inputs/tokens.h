// Pointer tokens for host tests of the generate image's callbacks. The program
// holds tokens: __ig_prepare_thread gives object 0's, and a pointer field's
// first value is its target's. A test calls the callbacks with tokens, and
// looks at the factory's bytes through real addresses.
#ifndef INPUTGEN_GPU_TEST_TOKENS_H
#define INPUTGEN_GPU_TEST_TOKENS_H

#include "inputgen_gpu_runtime_internal.h"
#include <cstdint>

// The token of Offset in object K of the launch whose object 0's token is
// Object0: the launch's object ids are consecutive.
inline char *objectToken(void *Object0, uint64_t K, int64_t Offset = 0) {
  return static_cast<char *>(Object0) +
         (K << (INPUTGEN_GPU_POINTER_OFFSET_BITS + 3)) + Offset;
}

// The real address of Offset in object K of the factory at Factory: object
// zero starts the pool, another object's bytes are in the piece its row of the
// piece table names. Every thread shares the objects, so Thread does not
// matter; it names the thread a test runs as.
inline char *objectData(void *Factory, uint32_t Thread, uint32_t K,
                        uint64_t Offset = 0) {
  (void)Thread;
  auto *Header = static_cast<InputGenGPUFactoryHeader *>(Factory);
  char *Pool = static_cast<char *>(Factory) +
               inputgenGPUPoolOffset(Header->NumGPUThreads, Header->MaxObjects);
  if (!K)
    return Pool + Offset;
  const auto *Row = reinterpret_cast<const InputGenGPUObjectPieces *>(
                        static_cast<char *>(Factory) +
                        inputgenGPUPieceTableOffset(Header->NumGPUThreads,
                                                    Header->MaxObjects)) +
                    (K - 1);
  uint64_t Start;
  uint32_t Piece = inputgenGPUPieceOf(uint64_t(Row->First) * 16, Offset, &Start);
  return Pool + uint64_t(Row->Bases[Piece]) * 16 + (Offset - Start);
}

// How far an object byte's mask is from it, and its saved input twice as far:
// the pool's size.
inline uint64_t maskDistance(void *Factory) {
  return static_cast<InputGenGPUFactoryHeader *>(Factory)->PoolBytes;
}

// The real address a token stands for, checked as the program's own accesses
// are: a store of no bytes resolves it and changes nothing. Call it after
// __ig_prepare_thread.
inline void *realAddress(void *Token) {
  return __ig_pre_store(Token, 0, 0, 1, INPUTGEN_GPU_VALUE_INTEGER);
}

#endif
